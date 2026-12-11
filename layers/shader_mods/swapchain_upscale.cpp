// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: `scale_mode=swapchain_upscale` implementation (swapchain_upscale.h).

#include "swapchain_upscale.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "frame_intercept.h"
#include "layer_state.h"
#include "overlay_render.h"
#include "shader_frames.h"
#include "shader_roles.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::SwapchainUpscale {

namespace {

struct VirtualImageSlot {
    VkImage virtual_image = VK_NULL_HANDLE;
    VkDeviceMemory virtual_memory = VK_NULL_HANDLE;
    VkImageView virtual_view = VK_NULL_HANDLE;
    VkImage real_image = VK_NULL_HANDLE;
    VkImageView real_view = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    bool fence_submitted = false;
    VkImageLayout virtual_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct SwapchainRecord {
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    VkImageUsageFlags real_usage = 0;
    bool scaled = false;
    uint32_t pool_family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::vector<VirtualImageSlot> slots;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkDestroySemaphore destroy_semaphore = nullptr;
    PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
};

struct VirtualExtentInfo {
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    VkDevice device = VK_NULL_HANDLE;
};

struct CommandVirtualState {
    VkDevice device = VK_NULL_HANDLE;
    bool in_virtual_pass = false;
    VkRenderPass current_render_pass = VK_NULL_HANDLE;
    VkFramebuffer current_framebuffer = VK_NULL_HANDLE;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    std::vector<VkViewport> app_viewports;
    std::vector<bool> app_viewport_set;
    std::vector<VkViewport> app_viewports_with_count;
    bool vp_with_count_ext = false;
    bool last_vp_was_with_count = false;
    std::vector<VkRect2D> app_scissors;
    std::vector<bool> app_scissor_set;
    std::vector<VkRect2D> app_scissors_with_count;
    bool sc_with_count_ext = false;
    bool last_sc_was_with_count = false;
};

struct GlobalState {
    std::mutex mutex;
    std::unordered_map<VkSwapchainKHR, SwapchainRecord> swapchains;
    std::unordered_map<VkImage, VirtualExtentInfo> virtual_image_extents;
    std::unordered_map<VkImage, VkImageLayout> virtual_image_layouts;
    std::unordered_map<VkImageView, VkImage> view_to_image;
    std::unordered_map<VkRenderPass, std::vector<VkImageLayout>> render_pass_final_layouts;
    std::unordered_map<VkCommandBuffer, CommandVirtualState> commands;
    std::unordered_map<VkCommandPool, std::unordered_set<VkCommandBuffer>> command_pool_buffers;
    std::unordered_map<VkQueue, uint32_t> queue_families;
    uint64_t presented_frames = 0;
};

GlobalState& State() {
    static GlobalState state;
    return state;
}

VkRect2D ScaleRect(const VkRect2D& rect, float scale_x, float scale_y, uint32_t render_w,
                   uint32_t render_h, uint32_t display_w, uint32_t display_h) {
    if (rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width == display_w &&
        rect.extent.height == display_h && render_w != 0 && render_h != 0) {
        return VkRect2D{{0, 0}, {render_w, render_h}};
    }
    const int64_t scaled_ox =
        std::llround(static_cast<double>(rect.offset.x) * static_cast<double>(scale_x));
    const int64_t scaled_oy =
        std::llround(static_cast<double>(rect.offset.y) * static_cast<double>(scale_y));
    const int64_t max_ox = render_w != 0 ? static_cast<int64_t>(render_w) : 0x7fffffffLL;
    const int64_t max_oy = render_h != 0 ? static_cast<int64_t>(render_h) : 0x7fffffffLL;
    const int32_t ox = static_cast<int32_t>(std::clamp<int64_t>(scaled_ox, 0, max_ox));
    const int32_t oy = static_cast<int32_t>(std::clamp<int64_t>(scaled_oy, 0, max_oy));

    uint32_t ew = 0;
    if (rect.extent.width > 0) {
        const int64_t raw_w =
            std::llround(static_cast<double>(rect.extent.width) * static_cast<double>(scale_x));
        const uint64_t clamped_w = static_cast<uint64_t>(std::max<int64_t>(1, raw_w));
        if (render_w != 0) {
            const uint64_t avail_w =
                static_cast<uint64_t>(ox) < render_w ? render_w - static_cast<uint64_t>(ox) : 0;
            ew = static_cast<uint32_t>(std::min<uint64_t>(clamped_w, avail_w));
        } else {
            ew = static_cast<uint32_t>(std::min<uint64_t>(clamped_w, 0x7fffffffULL));
        }
    }
    uint32_t eh = 0;
    if (rect.extent.height > 0) {
        const int64_t raw_h =
            std::llround(static_cast<double>(rect.extent.height) * static_cast<double>(scale_y));
        const uint64_t clamped_h = static_cast<uint64_t>(std::max<int64_t>(1, raw_h));
        if (render_h != 0) {
            const uint64_t avail_h =
                static_cast<uint64_t>(oy) < render_h ? render_h - static_cast<uint64_t>(oy) : 0;
            eh = static_cast<uint32_t>(std::min<uint64_t>(clamped_h, avail_h));
        } else {
            eh = static_cast<uint32_t>(std::min<uint64_t>(clamped_h, 0x7fffffffULL));
        }
    }
    return VkRect2D{{ox, oy}, {ew, eh}};
}

VkViewport ScaleViewport(const VkViewport& vp, float scale_x, float scale_y) {
    VkViewport out = vp;
    out.x = vp.x * scale_x;
    out.y = vp.y * scale_y;
    out.width = vp.width * scale_x;
    out.height = vp.height * scale_y;
    return out;
}

bool LookupDeviceVirtualExtentsLocked(const GlobalState& state, VkDevice device,
                                      uint32_t* out_render_w, uint32_t* out_render_h,
                                      uint32_t* out_display_w, uint32_t* out_display_h) {
    for (const auto& entry : state.swapchains) {
        const SwapchainRecord& rec = entry.second;
        if ((device == VK_NULL_HANDLE || rec.device == device) && rec.scaled && rec.render_w != 0 &&
            rec.render_h != 0 && rec.display_w != 0 && rec.display_h != 0) {
            *out_render_w = rec.render_w;
            *out_render_h = rec.render_h;
            *out_display_w = rec.display_w;
            *out_display_h = rec.display_h;
            return true;
        }
    }
    return false;
}

bool QueueFamilySupportsGraphics(const DeviceData& d, uint32_t family) {
    if (d.next_gipa == nullptr || d.instance == VK_NULL_HANDLE || d.physical == VK_NULL_HANDLE) {
        return true;
    }
    const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        d.next_gipa(d.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    if (get_families == nullptr) {
        return true;
    }
    uint32_t count = 0;
    get_families(d.physical, &count, nullptr);
    if (family >= count) {
        return false;
    }
    std::vector<VkQueueFamilyProperties> props(count);
    get_families(d.physical, &count, props.data());
    return (props[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
}

uint32_t FindMemoryType(const DeviceData& d, uint32_t type_bits,
                        VkMemoryPropertyFlags properties) {
    if (d.next_gipa == nullptr || d.instance == VK_NULL_HANDLE || d.physical == VK_NULL_HANDLE) {
        return UINT32_MAX;
    }
    const auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        d.next_gipa(d.instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (get_mem == nullptr) {
        return UINT32_MAX;
    }
    VkPhysicalDeviceMemoryProperties mem_props{};
    get_mem(d.physical, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (mem_props.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

void EraseViewsForImageLocked(GlobalState& state, VkImage image) {
    for (auto it = state.view_to_image.begin(); it != state.view_to_image.end();) {
        if (it->second == image) {
            it = state.view_to_image.erase(it);
        } else {
            ++it;
        }
    }
}

void DestroySwapchainRecord(SwapchainRecord* rec) {
    if (rec == nullptr || rec->device == VK_NULL_HANDLE) {
        return;
    }
    for (VirtualImageSlot& slot : rec->slots) {
        if (slot.fence_submitted && slot.fence != VK_NULL_HANDLE &&
            rec->wait_for_fences != nullptr) {
            rec->wait_for_fences(rec->device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
        }
        if (slot.virtual_view != VK_NULL_HANDLE) {
            Frames::ForgetImageView(slot.virtual_view);
            if (rec->destroy_image_view != nullptr) {
                rec->destroy_image_view(rec->device, slot.virtual_view, nullptr);
            }
        }
        if (slot.real_view != VK_NULL_HANDLE) {
            Frames::ForgetImageView(slot.real_view);
            if (rec->destroy_image_view != nullptr) {
                rec->destroy_image_view(rec->device, slot.real_view, nullptr);
            }
        }
        if (slot.virtual_image != VK_NULL_HANDLE) {
            Frames::ForgetImage(slot.virtual_image);
            if (rec->destroy_image != nullptr) {
                rec->destroy_image(rec->device, slot.virtual_image, nullptr);
            }
        }
        if (slot.virtual_memory != VK_NULL_HANDLE && rec->free_memory != nullptr) {
            rec->free_memory(rec->device, slot.virtual_memory, nullptr);
        }
        if (slot.fence != VK_NULL_HANDLE && rec->destroy_fence != nullptr) {
            rec->destroy_fence(rec->device, slot.fence, nullptr);
        }
        if (slot.semaphore != VK_NULL_HANDLE && rec->destroy_semaphore != nullptr) {
            rec->destroy_semaphore(rec->device, slot.semaphore, nullptr);
        }
    }
    if (rec->pool != VK_NULL_HANDLE && rec->destroy_command_pool != nullptr) {
        rec->destroy_command_pool(rec->device, rec->pool, nullptr);
    }
    *rec = SwapchainRecord{};
}

} // namespace

namespace detail {
bool ActiveSlow() {
    return FramePipeline::Synthesized::GetScaleMode() ==
               FramePipeline::Synthesized::ScaleMode::kSwapchainUpscale &&
           FramePipeline::Synthesized::Active();
}
} // namespace detail

void NoteQueue(VkQueue queue, uint32_t queue_family) {
    if (queue == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.queue_families[queue] = queue_family;
}

VkResult CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* info,
                            const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain) {
    const DeviceData& d = Device(device);
    if (d.create_swapchain == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!Active() || info == nullptr || swapchain == nullptr) {
        const VkResult res = d.create_swapchain(device, info, allocator, swapchain);
        if (res == VK_SUCCESS && Frames::Enabled()) {
            Frames::NoteSwapchain(*swapchain, info);
        }
        return res;
    }

    // The real swapchain only needs TRANSFER_DST for the present-time blit; asking for STORAGE or
    // for usage bits the surface does not advertise fails vkCreateSwapchainKHR
    // (VkSwapchainCreateInfoKHR-imageUsage-01276). Query the surface first and clamp imageExtent
    // to surface_caps.minImageExtent..maxImageExtent (VUID-VkSwapchainCreateInfoKHR-imageExtent-01274).
    VkSurfaceCapabilitiesKHR surface_caps{};
    bool have_surface_caps = false;
    if (d.next_gipa != nullptr && d.instance != VK_NULL_HANDLE && d.physical != VK_NULL_HANDLE &&
        info->surface != VK_NULL_HANDLE) {
        const auto get_caps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
            d.next_gipa(d.instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
        if (get_caps != nullptr &&
            get_caps(d.physical, info->surface, &surface_caps) == VK_SUCCESS) {
            have_surface_caps = true;
        }
    }

    uint32_t display_w = info->imageExtent.width;
    uint32_t display_h = info->imageExtent.height;
    FramePipeline::Synthesized::ExplicitDisplayResolution(&display_w, &display_h);
    if (have_surface_caps) {
        if (surface_caps.maxImageExtent.width > 0 &&
            surface_caps.maxImageExtent.width != 0xffffffffu) {
            display_w = std::clamp(display_w, surface_caps.minImageExtent.width,
                                   surface_caps.maxImageExtent.width);
        }
        if (surface_caps.maxImageExtent.height > 0 &&
            surface_caps.maxImageExtent.height != 0xffffffffu) {
            display_h = std::clamp(display_h, surface_caps.minImageExtent.height,
                                   surface_caps.maxImageExtent.height);
        }
    }

    uint32_t render_w = display_w;
    uint32_t render_h = display_h;
    if (!FramePipeline::Synthesized::ExplicitRenderResolution(&render_w, &render_h)) {
        const float rscale = FramePipeline::Synthesized::RenderScale();
        if (rscale > 0.0f && rscale < 1.0f) {
            render_w = FramePipeline::Synthesized::ScaledEven(display_w, rscale);
            render_h = FramePipeline::Synthesized::ScaledEven(display_h, rscale);
        }
    }

    const VkImageUsageFlags transfer_dst = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags transfer_src = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const bool can_blit_into_swapchain =
        !have_surface_caps || (surface_caps.supportedUsageFlags & transfer_dst) != 0;
    // The Insert menu's sharpness pass copies the presented image through a storage buffer; it
    // needs TRANSFER_SRC on the real image. Only ask for it when the surface advertises it.
    const bool can_read_swapchain =
        !have_surface_caps || (surface_caps.supportedUsageFlags & transfer_src) != 0;

    VkSwapchainCreateInfoKHR real_info = *info;
    real_info.imageExtent = {display_w, display_h};
    if (can_blit_into_swapchain) {
        real_info.imageUsage |= transfer_dst;
    }
    if (can_read_swapchain) {
        real_info.imageUsage |= transfer_src;
    }

    const VkResult res = d.create_swapchain(device, &real_info, allocator, swapchain);
    if (res != VK_SUCCESS) {
        return res;
    }
    Overlay::NoteSwapchain(device, &real_info, *swapchain);
    if (Frames::Enabled()) {
        Frames::NoteSwapchain(*swapchain, &real_info);
    }

    const bool scaled = can_blit_into_swapchain && render_w != 0 && render_h != 0 &&
                        (render_w < display_w || render_h < display_h);
    if (!can_blit_into_swapchain) {
        Log("bine-shader-mods: swapchain_upscale: surface does not support "
            "TRANSFER_DST on swapchain images, presenting at native %ux%u\n",
            display_w, display_h);
    }
    if (!scaled || d.get_swapchain_images == nullptr || d.create_image == nullptr ||
        d.get_image_memory_requirements == nullptr || d.allocate_memory == nullptr ||
        d.bind_image_memory == nullptr || d.create_image_view == nullptr ||
        d.create_command_pool == nullptr || d.allocate_command_buffers == nullptr ||
        d.create_fence == nullptr || d.create_semaphore == nullptr) {
        return VK_SUCCESS;
    }

    uint32_t img_count = 0;
    if (d.get_swapchain_images(device, *swapchain, &img_count, nullptr) != VK_SUCCESS ||
        img_count == 0) {
        return VK_SUCCESS;
    }
    std::vector<VkImage> real_images(img_count);
    if (d.get_swapchain_images(device, *swapchain, &img_count, real_images.data()) != VK_SUCCESS) {
        return VK_SUCCESS;
    }

    SwapchainRecord rec;
    rec.device = device;
    rec.swapchain = *swapchain;
    rec.format = info->imageFormat;
    rec.render_w = render_w;
    rec.render_h = render_h;
    rec.display_w = display_w;
    rec.display_h = display_h;
    rec.real_usage = real_info.imageUsage;
    rec.scaled = true;
    rec.pool_family = d.queue_family;
    rec.destroy_image_view = d.destroy_image_view;
    rec.destroy_image = d.destroy_image;
    rec.free_memory = d.free_memory;
    rec.destroy_fence = d.destroy_fence;
    rec.destroy_semaphore = d.destroy_semaphore;
    rec.destroy_command_pool = d.destroy_command_pool;
    rec.wait_for_fences = d.wait_for_fences;

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = rec.pool_family;
    if (d.create_command_pool(device, &pool_info, nullptr, &rec.pool) != VK_SUCCESS) {
        return VK_SUCCESS;
    }

    VkImageFormatListCreateInfo format_list{};
    bool has_format_list = false;
    if ((info->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0) {
        for (auto* node = static_cast<const VkBaseInStructure*>(info->pNext); node != nullptr;
             node = node->pNext) {
            if (node->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                format_list = *reinterpret_cast<const VkImageFormatListCreateInfo*>(node);
                format_list.pNext = nullptr;
                has_format_list = true;
                break;
            }
        }
    }

    rec.slots.resize(img_count);
    std::vector<VkImage> virt_handles;
    virt_handles.reserve(img_count);

    for (uint32_t i = 0; i < img_count; ++i) {
        VirtualImageSlot& slot = rec.slots[i];
        slot.real_image = real_images[i];

        VkImageCreateInfo img_info{};
        img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        if ((info->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0) {
            img_info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if (has_format_list) {
                img_info.pNext = &format_list;
            }
        }
        img_info.imageType = VK_IMAGE_TYPE_2D;
        img_info.format = info->imageFormat;
        img_info.extent = {render_w, render_h, 1};
        img_info.mipLevels = 1;
        img_info.arrayLayers = info->imageArrayLayers > 0 ? info->imageArrayLayers : 1;
        img_info.samples = VK_SAMPLE_COUNT_1_BIT;
        img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        img_info.usage = info->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        if (d.create_image(device, &img_info, nullptr, &slot.virtual_image) != VK_SUCCESS) {
            DestroySwapchainRecord(&rec);
            return VK_SUCCESS;
        }
        VkMemoryRequirements req{};
        d.get_image_memory_requirements(device, slot.virtual_image, &req);
        const uint32_t mem_type =
            FindMemoryType(d, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.allocationSize = req.size;
        alloc_info.memoryTypeIndex = mem_type;
        if (mem_type == UINT32_MAX ||
            d.allocate_memory(device, &alloc_info, nullptr, &slot.virtual_memory) != VK_SUCCESS ||
            d.bind_image_memory(device, slot.virtual_image, slot.virtual_memory, 0) !=
                VK_SUCCESS) {
            DestroySwapchainRecord(&rec);
            return VK_SUCCESS;
        }

        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = slot.virtual_image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = info->imageFormat;
        view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (d.create_image_view(device, &view_info, nullptr, &slot.virtual_view) != VK_SUCCESS) {
            DestroySwapchainRecord(&rec);
            return VK_SUCCESS;
        }
        view_info.image = slot.real_image;
        if (d.create_image_view(device, &view_info, nullptr, &slot.real_view) != VK_SUCCESS) {
            DestroySwapchainRecord(&rec);
            return VK_SUCCESS;
        }

        VkCommandBufferAllocateInfo cmd_alloc{};
        cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmd_alloc.commandPool = rec.pool;
        cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmd_alloc.commandBufferCount = 1;
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkSemaphoreCreateInfo sem_info{};
        sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (d.allocate_command_buffers(device, &cmd_alloc, &slot.cmd) != VK_SUCCESS ||
            d.create_fence(device, &fence_info, nullptr, &slot.fence) != VK_SUCCESS ||
            d.create_semaphore(device, &sem_info, nullptr, &slot.semaphore) != VK_SUCCESS) {
            DestroySwapchainRecord(&rec);
            return VK_SUCCESS;
        }
        if (slot.cmd != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            // A layer allocating a dispatchable VkCommandBuffer directly down the chain bypasses
            // the loader trampoline and must copy VkDevice's dispatch table pointer into the child.
            *reinterpret_cast<void**>(slot.cmd) = *reinterpret_cast<void* const*>(device);
        }

        Frames::NoteImage(slot.virtual_image, &img_info);
        Frames::NoteImageView(slot.virtual_view, slot.virtual_image, info->imageFormat);
        VkImageCreateInfo real_img_info = img_info;
        real_img_info.extent = {display_w, display_h, 1};
        Frames::NoteImage(slot.real_image, &real_img_info);
        Frames::NoteImageView(slot.real_view, slot.real_image, info->imageFormat);
        virt_handles.push_back(slot.virtual_image);
    }

    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        for (VkImage img : virt_handles) {
            state.virtual_image_extents[img] =
                VirtualExtentInfo{render_w, render_h, display_w, display_h, device};
            state.virtual_image_layouts[img] = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        state.swapchains[*swapchain] = std::move(rec);
    }
    Log("bine-shader-mods: swapchain_upscale: virtualized swapchain (%ux%u -> %ux%u, %u images)\n",
        render_w, render_h, display_w, display_h, img_count);
    return VK_SUCCESS;
}

void DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                         const VkAllocationCallbacks* allocator) {
    SwapchainRecord to_destroy;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.swapchains.find(swapchain);
        if (it != state.swapchains.end()) {
            for (const VirtualImageSlot& slot : it->second.slots) {
                state.virtual_image_extents.erase(slot.virtual_image);
                state.virtual_image_layouts.erase(slot.virtual_image);
                EraseViewsForImageLocked(state, slot.virtual_image);
            }
            to_destroy = std::move(it->second);
            state.swapchains.erase(it);
        }
    }
    DestroySwapchainRecord(&to_destroy);
    if (Frames::Enabled()) {
        Frames::ForgetSwapchain(swapchain);
    }
    if (Device(device).destroy_swapchain != nullptr) {
        Device(device).destroy_swapchain(device, swapchain, allocator);
    }
}

VkResult GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count,
                               VkImage* images) {
    const DeviceData& d = Device(device);
    if (d.get_swapchain_images == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!Active() || count == nullptr) {
        const VkResult res = d.get_swapchain_images(device, swapchain, count, images);
        if (res == VK_SUCCESS && images != nullptr && Frames::Enabled()) {
            Frames::NoteSwapchainImages(swapchain, *count, images);
        }
        return res;
    }

    std::vector<VkImage> virt_images;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    VkFormat virt_format = VK_FORMAT_UNDEFINED;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.swapchains.find(swapchain);
        if (it != state.swapchains.end() && it->second.scaled && !it->second.slots.empty()) {
            render_w = it->second.render_w;
            render_h = it->second.render_h;
            virt_format = it->second.format;
            virt_images.reserve(it->second.slots.size());
            for (const VirtualImageSlot& slot : it->second.slots) {
                virt_images.push_back(slot.virtual_image);
            }
        }
    }
    if (virt_images.empty()) {
        const VkResult res = d.get_swapchain_images(device, swapchain, count, images);
        if (res == VK_SUCCESS && images != nullptr && count != nullptr) {
            if (Frames::Enabled()) {
                Frames::NoteSwapchainImages(swapchain, *count, images);
            }
            // Not a virtual swapchain (render_scale=1.0 or no virtual images): the Insert menu
            // draws straight over the real images.
            Overlay::NoteSwapchainImages(swapchain, *count, images);
        }
        return res;
    }

    const uint32_t total = static_cast<uint32_t>(virt_images.size());
    if (images == nullptr) {
        *count = total;
        return VK_SUCCESS;
    }
    const uint32_t copy_count = std::min(*count, total);
    for (uint32_t i = 0; i < copy_count; ++i) {
        images[i] = virt_images[i];
    }
    *count = copy_count;
    if (Frames::Enabled()) {
        Frames::NoteSwapchainImages(swapchain, copy_count, images);
        // NoteSwapchainImages sets swapchain images' extent to swapchain_width/height; restore the
        // virtual images' render_w x render_h extent and real format so pass records see their
        // actual size and HDR/SDR classification.
        VkImageCreateInfo virt_info{};
        virt_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        virt_info.imageType = VK_IMAGE_TYPE_2D;
        virt_info.format = virt_format;
        virt_info.extent = {render_w, render_h, 1};
        virt_info.mipLevels = 1;
        virt_info.arrayLayers = 1;
        virt_info.samples = VK_SAMPLE_COUNT_1_BIT;
        virt_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        virt_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        for (uint32_t i = 0; i < copy_count; ++i) {
            Frames::NoteImage(images[i], &virt_info);
        }
    }
    return copy_count < total ? VK_INCOMPLETE : VK_SUCCESS;
}

void NoteImageView(VkImageView view, const VkImageViewCreateInfo* info) {
    if (!Active() || view == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    if (state.virtual_image_extents.find(info->image) != state.virtual_image_extents.end()) {
        state.view_to_image[view] = info->image;
    }
}

void ForgetImageView(VkImageView view) {
    if (!Active() || view == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.view_to_image.erase(view);
}

bool AdjustRenderPassCreateInfo(VkRenderPassCreateInfo* info,
                                std::vector<VkAttachmentDescription>* attachments,
                                std::vector<VkSubpassDescription>* subpasses,
                                std::vector<std::vector<VkAttachmentReference>>* color_refs,
                                std::vector<std::vector<VkAttachmentReference>>* resolve_refs,
                                std::vector<std::vector<VkAttachmentReference>>* input_refs,
                                std::vector<VkAttachmentReference>* depth_refs) {
    if (!Active() || info == nullptr || attachments == nullptr || subpasses == nullptr ||
        color_refs == nullptr || resolve_refs == nullptr || input_refs == nullptr ||
        depth_refs == nullptr) {
        return false;
    }
    bool changed = false;
    if (info->pAttachments != nullptr && info->attachmentCount > 0) {
        attachments->assign(info->pAttachments, info->pAttachments + info->attachmentCount);
        for (VkAttachmentDescription& att : *attachments) {
            if (att.initialLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                changed = true;
            }
            if (att.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                changed = true;
            }
        }
        if (changed) {
            info->pAttachments = attachments->data();
        }
    }
    if (info->pSubpasses != nullptr && info->subpassCount > 0) {
        subpasses->assign(info->pSubpasses, info->pSubpasses + info->subpassCount);
        color_refs->resize(info->subpassCount);
        resolve_refs->resize(info->subpassCount);
        input_refs->resize(info->subpassCount);
        depth_refs->resize(info->subpassCount);
        bool sub_changed = false;
        for (uint32_t s = 0; s < info->subpassCount; ++s) {
            VkSubpassDescription& sub = (*subpasses)[s];
            if (sub.pColorAttachments != nullptr && sub.colorAttachmentCount > 0) {
                (*color_refs)[s].assign(sub.pColorAttachments,
                                        sub.pColorAttachments + sub.colorAttachmentCount);
                for (VkAttachmentReference& ref : (*color_refs)[s]) {
                    if (ref.layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        sub_changed = true;
                    }
                }
                sub.pColorAttachments = (*color_refs)[s].data();
                if (sub.pResolveAttachments != nullptr) {
                    (*resolve_refs)[s].assign(sub.pResolveAttachments,
                                              sub.pResolveAttachments + sub.colorAttachmentCount);
                    for (VkAttachmentReference& ref : (*resolve_refs)[s]) {
                        if (ref.layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                            ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            sub_changed = true;
                        }
                    }
                    sub.pResolveAttachments = (*resolve_refs)[s].data();
                }
            }
            if (sub.pInputAttachments != nullptr && sub.inputAttachmentCount > 0) {
                (*input_refs)[s].assign(sub.pInputAttachments,
                                        sub.pInputAttachments + sub.inputAttachmentCount);
                for (VkAttachmentReference& ref : (*input_refs)[s]) {
                    if (ref.layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        sub_changed = true;
                    }
                }
                sub.pInputAttachments = (*input_refs)[s].data();
            }
            if (sub.pDepthStencilAttachment != nullptr) {
                (*depth_refs)[s] = *sub.pDepthStencilAttachment;
                if ((*depth_refs)[s].layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                    (*depth_refs)[s].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    sub_changed = true;
                }
                sub.pDepthStencilAttachment = &(*depth_refs)[s];
            }
        }
        if (sub_changed) {
            info->pSubpasses = subpasses->data();
            changed = true;
        }
    }
    return changed;
}

bool AdjustRenderPassCreateInfo2(VkRenderPassCreateInfo2* info,
                                 std::vector<VkAttachmentDescription2>* attachments,
                                 std::vector<VkSubpassDescription2>* subpasses,
                                 std::vector<std::vector<VkAttachmentReference2>>* color_refs,
                                 std::vector<std::vector<VkAttachmentReference2>>* resolve_refs,
                                 std::vector<std::vector<VkAttachmentReference2>>* input_refs,
                                 std::vector<VkAttachmentReference2>* depth_refs) {
    if (!Active() || info == nullptr || attachments == nullptr || subpasses == nullptr ||
        color_refs == nullptr || resolve_refs == nullptr || input_refs == nullptr ||
        depth_refs == nullptr) {
        return false;
    }
    bool changed = false;
    if (info->pAttachments != nullptr && info->attachmentCount > 0) {
        attachments->assign(info->pAttachments, info->pAttachments + info->attachmentCount);
        for (VkAttachmentDescription2& att : *attachments) {
            if (att.initialLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                changed = true;
            }
            if (att.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                changed = true;
            }
        }
        if (changed) {
            info->pAttachments = attachments->data();
        }
    }
    if (info->pSubpasses != nullptr && info->subpassCount > 0) {
        subpasses->assign(info->pSubpasses, info->pSubpasses + info->subpassCount);
        color_refs->resize(info->subpassCount);
        resolve_refs->resize(info->subpassCount);
        input_refs->resize(info->subpassCount);
        depth_refs->resize(info->subpassCount);
        bool sub_changed = false;
        for (uint32_t s = 0; s < info->subpassCount; ++s) {
            VkSubpassDescription2& sub = (*subpasses)[s];
            if (sub.pColorAttachments != nullptr && sub.colorAttachmentCount > 0) {
                (*color_refs)[s].assign(sub.pColorAttachments,
                                        sub.pColorAttachments + sub.colorAttachmentCount);
                for (VkAttachmentReference2& ref : (*color_refs)[s]) {
                    if (ref.layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        sub_changed = true;
                    }
                }
                sub.pColorAttachments = (*color_refs)[s].data();
                if (sub.pResolveAttachments != nullptr) {
                    (*resolve_refs)[s].assign(sub.pResolveAttachments,
                                              sub.pResolveAttachments + sub.colorAttachmentCount);
                    for (VkAttachmentReference2& ref : (*resolve_refs)[s]) {
                        if (ref.layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                            ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            sub_changed = true;
                        }
                    }
                    sub.pResolveAttachments = (*resolve_refs)[s].data();
                }
            }
            if (sub.pInputAttachments != nullptr && sub.inputAttachmentCount > 0) {
                (*input_refs)[s].assign(sub.pInputAttachments,
                                        sub.pInputAttachments + sub.inputAttachmentCount);
                for (VkAttachmentReference2& ref : (*input_refs)[s]) {
                    if (ref.layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        sub_changed = true;
                    }
                }
                sub.pInputAttachments = (*input_refs)[s].data();
            }
            if (sub.pDepthStencilAttachment != nullptr) {
                (*depth_refs)[s] = *sub.pDepthStencilAttachment;
                if ((*depth_refs)[s].layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                    (*depth_refs)[s].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    sub_changed = true;
                }
                sub.pDepthStencilAttachment = &(*depth_refs)[s];
            }
        }
        if (sub_changed) {
            info->pSubpasses = subpasses->data();
            changed = true;
        }
    }
    return changed;
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info) {
    if (!Active() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    std::vector<VkImageLayout> finals(info->attachmentCount, VK_IMAGE_LAYOUT_UNDEFINED);
    for (uint32_t i = 0; i < info->attachmentCount; ++i) {
        finals[i] = info->pAttachments[i].finalLayout;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_pass_final_layouts[pass] = std::move(finals);
}

void NoteRenderPass2(VkRenderPass pass, const VkRenderPassCreateInfo2* info) {
    if (!Active() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    std::vector<VkImageLayout> finals(info->attachmentCount, VK_IMAGE_LAYOUT_UNDEFINED);
    for (uint32_t i = 0; i < info->attachmentCount; ++i) {
        finals[i] = info->pAttachments[i].finalLayout;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_pass_final_layouts[pass] = std::move(finals);
}

void ForgetRenderPass(VkRenderPass pass) {
    if (!Active() || pass == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_pass_final_layouts.erase(pass);
}

bool AdjustGraphicsPipelineCreateInfos(
    VkDevice device, uint32_t count, VkGraphicsPipelineCreateInfo* infos,
    std::vector<VkPipelineViewportStateCreateInfo>* vp_states,
    std::vector<std::vector<VkViewport>>* scaled_viewports,
    std::vector<std::vector<VkRect2D>>* scaled_scissors) {
    if (!Active() || infos == nullptr || count == 0 || vp_states == nullptr ||
        scaled_viewports == nullptr || scaled_scissors == nullptr) {
        return false;
    }
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (!LookupDeviceVirtualExtentsLocked(state, device, &render_w, &render_h, &display_w,
                                              &display_h)) {
            return false;
        }
    }
    const float scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
    const float scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
    vp_states->resize(count);
    scaled_viewports->resize(count);
    scaled_scissors->resize(count);
    bool any = false;
    for (uint32_t i = 0; i < count; ++i) {
        if (infos[i].pViewportState == nullptr) {
            continue;
        }
        bool dyn_vp = false;
        bool dyn_sc = false;
        if (infos[i].pDynamicState != nullptr && infos[i].pDynamicState->pDynamicStates != nullptr) {
            for (uint32_t d = 0; d < infos[i].pDynamicState->dynamicStateCount; ++d) {
                const VkDynamicState ds = infos[i].pDynamicState->pDynamicStates[d];
                if (ds == VK_DYNAMIC_STATE_VIEWPORT || ds == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT) {
                    dyn_vp = true;
                } else if (ds == VK_DYNAMIC_STATE_SCISSOR ||
                           ds == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT) {
                    dyn_sc = true;
                }
            }
        }
        (*vp_states)[i] = *infos[i].pViewportState;
        bool modified = false;
        if (!dyn_vp && infos[i].pViewportState->pViewports != nullptr &&
            infos[i].pViewportState->viewportCount > 0) {
            (*scaled_viewports)[i].assign(infos[i].pViewportState->pViewports,
                                          infos[i].pViewportState->pViewports +
                                              infos[i].pViewportState->viewportCount);
            for (VkViewport& vp : (*scaled_viewports)[i]) {
                const uint32_t vpw =
                    static_cast<uint32_t>(std::llround(std::fabs(static_cast<double>(vp.width))));
                const uint32_t vph =
                    static_cast<uint32_t>(std::llround(std::fabs(static_cast<double>(vp.height))));
                if (vpw == display_w && vph == display_h) {
                    vp = ScaleViewport(vp, scale_x, scale_y);
                    modified = true;
                }
            }
            if (modified) {
                (*vp_states)[i].pViewports = (*scaled_viewports)[i].data();
            }
        }
        if (!dyn_sc && infos[i].pViewportState->pScissors != nullptr &&
            infos[i].pViewportState->scissorCount > 0) {
            (*scaled_scissors)[i].assign(infos[i].pViewportState->pScissors,
                                         infos[i].pViewportState->pScissors +
                                             infos[i].pViewportState->scissorCount);
            bool sc_mod = false;
            for (VkRect2D& sc : (*scaled_scissors)[i]) {
                if (sc.extent.width > render_w || sc.extent.height > render_h) {
                    sc = ScaleRect(sc, scale_x, scale_y, render_w, render_h, display_w, display_h);
                    sc_mod = true;
                }
            }
            if (sc_mod) {
                (*vp_states)[i].pScissors = (*scaled_scissors)[i].data();
                modified = true;
            }
        }
        if (modified) {
            infos[i].pViewportState = &(*vp_states)[i];
            any = true;
        }
    }
    return any;
}

void AdjustFramebufferCreateInfo(VkDevice /*device*/, VkFramebufferCreateInfo* info) {
    if (!Active() || info == nullptr || info->pAttachments == nullptr) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    for (uint32_t i = 0; i < info->attachmentCount; ++i) {
        const auto vit = state.view_to_image.find(info->pAttachments[i]);
        if (vit == state.view_to_image.end()) {
            continue;
        }
        const auto eit = state.virtual_image_extents.find(vit->second);
        if (eit != state.virtual_image_extents.end()) {
            info->width = std::min(info->width, eit->second.render_w);
            info->height = std::min(info->height, eit->second.render_h);
        }
    }
}

void AdjustRenderPassBeginInfo(VkCommandBuffer cmd, VkRenderPassBeginInfo* info) {
    if (!Active() || info == nullptr) {
        return;
    }
    const std::vector<VkImageView> views = Frames::LookupFramebuffer(info->framebuffer);
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    CommandVirtualState& cs = state.commands[cmd];
    if (cs.device == VK_NULL_HANDLE) {
        cs.device = Device(cmd).device;
    }
    cs.in_virtual_pass = false;
    cs.current_render_pass = info->renderPass;
    cs.current_framebuffer = info->framebuffer;
    for (VkImageView v : views) {
        const auto vit = state.view_to_image.find(v);
        if (vit == state.view_to_image.end()) {
            continue;
        }
        const auto eit = state.virtual_image_extents.find(vit->second);
        if (eit != state.virtual_image_extents.end()) {
            cs.in_virtual_pass = true;
            cs.render_w = eit->second.render_w;
            cs.render_h = eit->second.render_h;
            cs.display_w = eit->second.display_w;
            cs.display_h = eit->second.display_h;
            const float sx = cs.display_w != 0
                                 ? static_cast<float>(cs.render_w) / static_cast<float>(cs.display_w)
                                 : 1.0f;
            const float sy = cs.display_h != 0
                                 ? static_cast<float>(cs.render_h) / static_cast<float>(cs.display_h)
                                 : 1.0f;
            if (static_cast<uint32_t>(std::max(0, info->renderArea.offset.x)) +
                        info->renderArea.extent.width >
                    cs.render_w ||
                static_cast<uint32_t>(std::max(0, info->renderArea.offset.y)) +
                        info->renderArea.extent.height >
                    cs.render_h) {
                info->renderArea = ScaleRect(info->renderArea, sx, sy, cs.render_w, cs.render_h,
                                             cs.display_w, cs.display_h);
            }
            break;
        }
    }
}

void AfterBeginRenderPass(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    struct ViewportSpan {
        uint32_t first = 0;
        std::vector<VkViewport> items;
    };
    struct ScissorSpan {
        uint32_t first = 0;
        std::vector<VkRect2D> items;
    };
    std::vector<ViewportSpan> vp_spans;
    std::vector<VkViewport> vp_with_count;
    bool use_vp_count = false;
    bool use_vp_ext = false;
    std::vector<ScissorSpan> sc_spans;
    std::vector<VkRect2D> sc_with_count;
    bool use_sc_count = false;
    bool use_sc_ext = false;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.commands.find(cmd);
        if (it == state.commands.end() || !it->second.in_virtual_pass ||
            it->second.display_w == 0 || it->second.display_h == 0) {
            return;
        }
        const CommandVirtualState& cs = it->second;
        const float sx = static_cast<float>(cs.render_w) / static_cast<float>(cs.display_w);
        const float sy = static_cast<float>(cs.render_h) / static_cast<float>(cs.display_h);
        if (cs.last_vp_was_with_count && !cs.app_viewports_with_count.empty()) {
            use_vp_count = true;
            use_vp_ext = cs.vp_with_count_ext;
            vp_with_count = cs.app_viewports_with_count;
            for (VkViewport& vp : vp_with_count) {
                if (std::fabs(vp.width) > static_cast<float>(cs.render_w) ||
                    std::fabs(vp.height) > static_cast<float>(cs.render_h)) {
                    vp = ScaleViewport(vp, sx, sy);
                }
            }
        } else {
            size_t idx = 0;
            while (idx < cs.app_viewports.size() && idx < cs.app_viewport_set.size()) {
                if (!cs.app_viewport_set[idx]) {
                    ++idx;
                    continue;
                }
                ViewportSpan span;
                span.first = static_cast<uint32_t>(idx);
                while (idx < cs.app_viewports.size() && idx < cs.app_viewport_set.size() &&
                       cs.app_viewport_set[idx]) {
                    VkViewport vp = cs.app_viewports[idx];
                    if (std::fabs(vp.width) > static_cast<float>(cs.render_w) ||
                        std::fabs(vp.height) > static_cast<float>(cs.render_h)) {
                        vp = ScaleViewport(vp, sx, sy);
                    }
                    span.items.push_back(vp);
                    ++idx;
                }
                vp_spans.push_back(std::move(span));
            }
        }
        if (cs.last_sc_was_with_count && !cs.app_scissors_with_count.empty()) {
            use_sc_count = true;
            use_sc_ext = cs.sc_with_count_ext;
            sc_with_count = cs.app_scissors_with_count;
            for (VkRect2D& sc : sc_with_count) {
                if (sc.extent.width > cs.render_w || sc.extent.height > cs.render_h) {
                    sc = ScaleRect(sc, sx, sy, cs.render_w, cs.render_h, cs.display_w, cs.display_h);
                }
            }
        } else {
            size_t idx = 0;
            while (idx < cs.app_scissors.size() && idx < cs.app_scissor_set.size()) {
                if (!cs.app_scissor_set[idx]) {
                    ++idx;
                    continue;
                }
                ScissorSpan span;
                span.first = static_cast<uint32_t>(idx);
                while (idx < cs.app_scissors.size() && idx < cs.app_scissor_set.size() &&
                       cs.app_scissor_set[idx]) {
                    VkRect2D sc = cs.app_scissors[idx];
                    if (sc.extent.width > cs.render_w || sc.extent.height > cs.render_h) {
                        sc = ScaleRect(sc, sx, sy, cs.render_w, cs.render_h, cs.display_w,
                                       cs.display_h);
                    }
                    span.items.push_back(sc);
                    ++idx;
                }
                sc_spans.push_back(std::move(span));
            }
        }
    }
    const DeviceData& d = Device(cmd);
    if (use_vp_count && !vp_with_count.empty()) {
        const auto fn = use_vp_ext ? d.cmd_set_viewport_with_count_ext : d.cmd_set_viewport_with_count;
        if (fn != nullptr) {
            fn(cmd, static_cast<uint32_t>(vp_with_count.size()), vp_with_count.data());
        }
    } else if (d.cmd_set_viewport != nullptr) {
        for (const ViewportSpan& span : vp_spans) {
            d.cmd_set_viewport(cmd, span.first, static_cast<uint32_t>(span.items.size()),
                               span.items.data());
        }
    }
    if (use_sc_count && !sc_with_count.empty()) {
        const auto fn = use_sc_ext ? d.cmd_set_scissor_with_count_ext : d.cmd_set_scissor_with_count;
        if (fn != nullptr) {
            fn(cmd, static_cast<uint32_t>(sc_with_count.size()), sc_with_count.data());
        }
    } else if (d.cmd_set_scissor != nullptr) {
        for (const ScissorSpan& span : sc_spans) {
            d.cmd_set_scissor(cmd, span.first, static_cast<uint32_t>(span.items.size()),
                              span.items.data());
        }
    }
}

void EndRenderPass(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.commands.find(cmd);
        if (it != state.commands.end()) {
            rp = it->second.current_render_pass;
            fb = it->second.current_framebuffer;
            it->second.in_virtual_pass = false;
            it->second.current_render_pass = VK_NULL_HANDLE;
            it->second.current_framebuffer = VK_NULL_HANDLE;
        }
    }
    if (rp != VK_NULL_HANDLE && fb != VK_NULL_HANDLE) {
        const std::vector<VkImageView> views = Frames::LookupFramebuffer(fb);
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto rpit = state.render_pass_final_layouts.find(rp);
        if (rpit != state.render_pass_final_layouts.end()) {
            for (size_t i = 0; i < views.size() && i < rpit->second.size(); ++i) {
                const auto vit = state.view_to_image.find(views[i]);
                if (vit != state.view_to_image.end() &&
                    rpit->second[i] != VK_IMAGE_LAYOUT_UNDEFINED) {
                    state.virtual_image_layouts[vit->second] = rpit->second[i];
                }
            }
        }
    }
}

void AdjustRenderingInfo(VkCommandBuffer cmd, VkRenderingInfo* info) {
    if (!Active() || info == nullptr || info->pColorAttachments == nullptr) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    CommandVirtualState& cs = state.commands[cmd];
    if (cs.device == VK_NULL_HANDLE) {
        cs.device = Device(cmd).device;
    }
    cs.in_virtual_pass = false;
    for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
        const VkImageView v = info->pColorAttachments[i].imageView;
        const auto vit = state.view_to_image.find(v);
        if (vit == state.view_to_image.end()) {
            continue;
        }
        if (info->pColorAttachments[i].imageLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            state.virtual_image_layouts[vit->second] = info->pColorAttachments[i].imageLayout;
        }
        const auto eit = state.virtual_image_extents.find(vit->second);
        if (eit != state.virtual_image_extents.end()) {
            cs.in_virtual_pass = true;
            cs.render_w = eit->second.render_w;
            cs.render_h = eit->second.render_h;
            cs.display_w = eit->second.display_w;
            cs.display_h = eit->second.display_h;
            const float sx = cs.display_w != 0
                                 ? static_cast<float>(cs.render_w) / static_cast<float>(cs.display_w)
                                 : 1.0f;
            const float sy = cs.display_h != 0
                                 ? static_cast<float>(cs.render_h) / static_cast<float>(cs.display_h)
                                 : 1.0f;
            if (static_cast<uint32_t>(std::max(0, info->renderArea.offset.x)) +
                        info->renderArea.extent.width >
                    cs.render_w ||
                static_cast<uint32_t>(std::max(0, info->renderArea.offset.y)) +
                        info->renderArea.extent.height >
                    cs.render_h) {
                info->renderArea = ScaleRect(info->renderArea, sx, sy, cs.render_w, cs.render_h,
                                             cs.display_w, cs.display_h);
            }
        }
    }
}

void AfterBeginRendering(VkCommandBuffer cmd) { AfterBeginRenderPass(cmd); }

void EndRendering(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.commands.find(cmd);
    if (it != state.commands.end()) {
        it->second.in_virtual_pass = false;
    }
}

void CmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                    const VkViewport* viewports) {
    const DeviceData& d = Device(cmd);
    if (!Active() || viewports == nullptr || count == 0) {
        if (d.cmd_set_viewport != nullptr) {
            d.cmd_set_viewport(cmd, first, count, viewports);
        }
        return;
    }
    bool should_scale = false;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        CommandVirtualState& cs = state.commands[cmd];
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = d.device;
        }
        if (cs.app_viewports.size() < first + count) {
            cs.app_viewports.resize(first + count);
            cs.app_viewport_set.resize(first + count, false);
        }
        for (uint32_t i = 0; i < count; ++i) {
            cs.app_viewports[first + i] = viewports[i];
            cs.app_viewport_set[first + i] = true;
        }
        cs.last_vp_was_with_count = false;
        if (cs.in_virtual_pass && cs.display_w != 0 && cs.display_h != 0) {
            should_scale = true;
            render_w = cs.render_w;
            render_h = cs.render_h;
            display_w = cs.display_w;
            display_h = cs.display_h;
        }
    }
    if (!should_scale) {
        if (d.cmd_set_viewport != nullptr) {
            d.cmd_set_viewport(cmd, first, count, viewports);
        }
        return;
    }
    const float sx = static_cast<float>(render_w) / static_cast<float>(display_w);
    const float sy = static_cast<float>(render_h) / static_cast<float>(display_h);
    std::vector<VkViewport> scaled(viewports, viewports + count);
    for (VkViewport& vp : scaled) {
        if (std::fabs(vp.width) > static_cast<float>(render_w) ||
            std::fabs(vp.height) > static_cast<float>(render_h)) {
            vp = ScaleViewport(vp, sx, sy);
        }
    }
    if (d.cmd_set_viewport != nullptr) {
        d.cmd_set_viewport(cmd, first, count, scaled.data());
    }
}

void CmdSetScissor(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkRect2D* scissors) {
    const DeviceData& d = Device(cmd);
    if (!Active() || scissors == nullptr || count == 0) {
        if (d.cmd_set_scissor != nullptr) {
            d.cmd_set_scissor(cmd, first, count, scissors);
        }
        return;
    }
    bool should_scale = false;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        CommandVirtualState& cs = state.commands[cmd];
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = d.device;
        }
        if (cs.app_scissors.size() < first + count) {
            cs.app_scissors.resize(first + count);
            cs.app_scissor_set.resize(first + count, false);
        }
        for (uint32_t i = 0; i < count; ++i) {
            cs.app_scissors[first + i] = scissors[i];
            cs.app_scissor_set[first + i] = true;
        }
        cs.last_sc_was_with_count = false;
        if (cs.in_virtual_pass && cs.display_w != 0 && cs.display_h != 0) {
            should_scale = true;
            render_w = cs.render_w;
            render_h = cs.render_h;
            display_w = cs.display_w;
            display_h = cs.display_h;
        }
    }
    if (!should_scale) {
        if (d.cmd_set_scissor != nullptr) {
            d.cmd_set_scissor(cmd, first, count, scissors);
        }
        return;
    }
    const float sx = static_cast<float>(render_w) / static_cast<float>(display_w);
    const float sy = static_cast<float>(render_h) / static_cast<float>(display_h);
    std::vector<VkRect2D> scaled(scissors, scissors + count);
    for (VkRect2D& sc : scaled) {
        if (sc.extent.width > render_w || sc.extent.height > render_h) {
            sc = ScaleRect(sc, sx, sy, render_w, render_h, display_w, display_h);
        }
    }
    if (d.cmd_set_scissor != nullptr) {
        d.cmd_set_scissor(cmd, first, count, scaled.data());
    }
}

void CmdSetViewportWithCount(VkCommandBuffer cmd, uint32_t count, const VkViewport* viewports,
                             bool ext) {
    const DeviceData& d = Device(cmd);
    const auto fn = ext ? d.cmd_set_viewport_with_count_ext : d.cmd_set_viewport_with_count;
    if (!Active() || viewports == nullptr || count == 0) {
        if (fn != nullptr) {
            fn(cmd, count, viewports);
        }
        return;
    }
    bool should_scale = false;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        CommandVirtualState& cs = state.commands[cmd];
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = d.device;
        }
        cs.app_viewports_with_count.assign(viewports, viewports + count);
        cs.vp_with_count_ext = ext;
        cs.last_vp_was_with_count = true;
        if (cs.in_virtual_pass && cs.display_w != 0 && cs.display_h != 0) {
            should_scale = true;
            render_w = cs.render_w;
            render_h = cs.render_h;
            display_w = cs.display_w;
            display_h = cs.display_h;
        }
    }
    if (!should_scale) {
        if (fn != nullptr) {
            fn(cmd, count, viewports);
        }
        return;
    }
    const float sx = static_cast<float>(render_w) / static_cast<float>(display_w);
    const float sy = static_cast<float>(render_h) / static_cast<float>(display_h);
    std::vector<VkViewport> scaled(viewports, viewports + count);
    for (VkViewport& vp : scaled) {
        if (std::fabs(vp.width) > static_cast<float>(render_w) ||
            std::fabs(vp.height) > static_cast<float>(render_h)) {
            vp = ScaleViewport(vp, sx, sy);
        }
    }
    if (fn != nullptr) {
        fn(cmd, count, scaled.data());
    }
}

void CmdSetScissorWithCount(VkCommandBuffer cmd, uint32_t count, const VkRect2D* scissors,
                            bool ext) {
    const DeviceData& d = Device(cmd);
    const auto fn = ext ? d.cmd_set_scissor_with_count_ext : d.cmd_set_scissor_with_count;
    if (!Active() || scissors == nullptr || count == 0) {
        if (fn != nullptr) {
            fn(cmd, count, scissors);
        }
        return;
    }
    bool should_scale = false;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        CommandVirtualState& cs = state.commands[cmd];
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = d.device;
        }
        cs.app_scissors_with_count.assign(scissors, scissors + count);
        cs.sc_with_count_ext = ext;
        cs.last_sc_was_with_count = true;
        if (cs.in_virtual_pass && cs.display_w != 0 && cs.display_h != 0) {
            should_scale = true;
            render_w = cs.render_w;
            render_h = cs.render_h;
            display_w = cs.display_w;
            display_h = cs.display_h;
        }
    }
    if (!should_scale) {
        if (fn != nullptr) {
            fn(cmd, count, scissors);
        }
        return;
    }
    const float sx = static_cast<float>(render_w) / static_cast<float>(display_w);
    const float sy = static_cast<float>(render_h) / static_cast<float>(display_h);
    std::vector<VkRect2D> scaled(scissors, scissors + count);
    for (VkRect2D& sc : scaled) {
        if (sc.extent.width > render_w || sc.extent.height > render_h) {
            sc = ScaleRect(sc, sx, sy, render_w, render_h, display_w, display_h);
        }
    }
    if (fn != nullptr) {
        fn(cmd, count, scaled.data());
    }
}

void BeginCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    const VkDevice dev = Device(cmd).device;
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    CommandVirtualState cs;
    cs.device = dev;
    state.commands[cmd] = std::move(cs);
}

void ResetCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.commands.erase(cmd);
}

void ForgetCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.commands.erase(cmd);
}

void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (!Active() || buffers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    std::unordered_set<VkCommandBuffer>& children = state.command_pool_buffers[pool];
    for (uint32_t i = 0; i < count; ++i) {
        children.insert(buffers[i]);
        state.commands.erase(buffers[i]);
    }
}

void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (!Active() || buffers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.command_pool_buffers.find(pool);
    for (uint32_t i = 0; i < count; ++i) {
        state.commands.erase(buffers[i]);
        if (it != state.command_pool_buffers.end()) {
            it->second.erase(buffers[i]);
        }
    }
    if (it != state.command_pool_buffers.end() && it->second.empty()) {
        state.command_pool_buffers.erase(it);
    }
}

void ResetCommandPool(VkCommandPool pool) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.command_pool_buffers.find(pool);
    if (it == state.command_pool_buffers.end()) {
        return;
    }
    for (VkCommandBuffer cmd : it->second) {
        state.commands.erase(cmd);
    }
}

void ForgetCommandPool(VkCommandPool pool) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.command_pool_buffers.find(pool);
    if (it == state.command_pool_buffers.end()) {
        return;
    }
    for (VkCommandBuffer cmd : it->second) {
        state.commands.erase(cmd);
    }
    state.command_pool_buffers.erase(it);
}

void NotePipelineBarrier(VkCommandBuffer /*cmd*/, uint32_t count, VkImageMemoryBarrier* barriers) {
    if (!Active() || barriers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    for (uint32_t i = 0; i < count; ++i) {
        const auto it = state.virtual_image_layouts.find(barriers[i].image);
        if (it != state.virtual_image_layouts.end()) {
            if (barriers[i].oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                barriers[i].oldLayout = it->second != VK_IMAGE_LAYOUT_UNDEFINED
                                            ? it->second
                                            : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            if (barriers[i].newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                barriers[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            }
            if (barriers[i].newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                it->second = barriers[i].newLayout;
            }
        }
    }
}

bool RewriteDependencyInfo(VkDependencyInfo* info, std::vector<VkImageMemoryBarrier2>* storage) {
    if (!Active() || info == nullptr || storage == nullptr || info->pImageMemoryBarriers == nullptr ||
        info->imageMemoryBarrierCount == 0) {
        return false;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    bool rewritten = false;
    storage->assign(info->pImageMemoryBarriers,
                    info->pImageMemoryBarriers + info->imageMemoryBarrierCount);
    for (VkImageMemoryBarrier2& b : *storage) {
        const auto it = state.virtual_image_layouts.find(b.image);
        if (it == state.virtual_image_layouts.end()) {
            continue;
        }
        if (b.oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            b.oldLayout = it->second != VK_IMAGE_LAYOUT_UNDEFINED
                              ? it->second
                              : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            rewritten = true;
        }
        if (b.newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            rewritten = true;
        }
        if (b.newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            it->second = b.newLayout;
        }
    }
    if (rewritten) {
        info->pImageMemoryBarriers = storage->data();
    }
    return rewritten;
}

VkResult QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
    const DeviceData& d = Device(queue);
    if (d.queue_present == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!Active() || info == nullptr || info->swapchainCount == 0 || info->pSwapchains == nullptr ||
        info->pImageIndices == nullptr) {
        return d.queue_present(queue, info);
    }

    VkSwapchainKHR target_swapchain = info->pSwapchains[0];
    uint32_t img_index = info->pImageIndices[0];
    VirtualImageSlot slot_copy;
    VkFence fence_to_wait = VK_NULL_HANDLE;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags real_usage = 0;
    VkImageLayout virt_old_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    uint64_t frame_num = 0;
    bool is_virtual = false;
    uint32_t q_family = d.queue_family;
    uint32_t pool_family = d.queue_family;
    bool need_pool_rebind = false;
    std::vector<VkFence> all_fences_to_wait;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (const auto qit = state.queue_families.find(queue); qit != state.queue_families.end()) {
            q_family = qit->second;
        }
        const auto it = state.swapchains.find(target_swapchain);
        if (it != state.swapchains.end() && it->second.scaled &&
            img_index < it->second.slots.size()) {
            SwapchainRecord& rec = it->second;
            pool_family = rec.pool_family;
            if (q_family != rec.pool_family && QueueFamilySupportsGraphics(d, q_family)) {
                need_pool_rebind = true;
                for (VirtualImageSlot& s : rec.slots) {
                    if (s.fence_submitted && s.fence != VK_NULL_HANDLE) {
                        all_fences_to_wait.push_back(s.fence);
                        s.fence_submitted = false;
                    }
                }
            } else {
                VirtualImageSlot& slot = rec.slots[img_index];
                if (slot.fence_submitted && slot.fence != VK_NULL_HANDLE) {
                    fence_to_wait = slot.fence;
                    slot.fence_submitted = false;
                }
            }
            slot_copy = rec.slots[img_index];
            render_w = rec.render_w;
            render_h = rec.render_h;
            display_w = rec.display_w;
            display_h = rec.display_h;
            format = rec.format;
            real_usage = rec.real_usage;
            const auto lit = state.virtual_image_layouts.find(slot_copy.virtual_image);
            if (lit != state.virtual_image_layouts.end() &&
                lit->second != VK_IMAGE_LAYOUT_UNDEFINED) {
                virt_old_layout = lit->second;
            }
            state.virtual_image_layouts[slot_copy.virtual_image] =
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            frame_num = ++state.presented_frames;
            is_virtual = true;
        }
    }

    // Never hold GlobalState::mutex while waiting on GPU fences.
    if (!all_fences_to_wait.empty() && d.wait_for_fences != nullptr && d.reset_fences != nullptr) {
        d.wait_for_fences(d.device, static_cast<uint32_t>(all_fences_to_wait.size()),
                          all_fences_to_wait.data(), VK_TRUE, UINT64_MAX);
        d.reset_fences(d.device, static_cast<uint32_t>(all_fences_to_wait.size()),
                       all_fences_to_wait.data());
    } else if (fence_to_wait != VK_NULL_HANDLE && d.wait_for_fences != nullptr &&
               d.reset_fences != nullptr) {
        d.wait_for_fences(d.device, 1, &fence_to_wait, VK_TRUE, UINT64_MAX);
        d.reset_fences(d.device, 1, &fence_to_wait);
    }

    if (need_pool_rebind && d.create_command_pool != nullptr &&
        d.allocate_command_buffers != nullptr) {
        VkCommandPool old_pool = VK_NULL_HANDLE;
        VkCommandPool new_pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = q_family;
        if (d.create_command_pool(d.device, &pool_info, nullptr, &new_pool) == VK_SUCCESS) {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            const auto it = state.swapchains.find(target_swapchain);
            if (it != state.swapchains.end() && img_index < it->second.slots.size()) {
                SwapchainRecord& rec = it->second;
                old_pool = rec.pool;
                rec.pool = new_pool;
                rec.pool_family = q_family;
                pool_family = q_family;
                for (VirtualImageSlot& s : rec.slots) {
                    VkCommandBufferAllocateInfo cmd_alloc{};
                    cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                    cmd_alloc.commandPool = rec.pool;
                    cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    cmd_alloc.commandBufferCount = 1;
                    if (d.allocate_command_buffers(d.device, &cmd_alloc, &s.cmd) == VK_SUCCESS &&
                        s.cmd != VK_NULL_HANDLE && d.device != VK_NULL_HANDLE) {
                        *reinterpret_cast<void**>(s.cmd) =
                            *reinterpret_cast<void* const*>(d.device);
                    }
                }
                slot_copy = rec.slots[img_index];
            } else {
                old_pool = new_pool;
            }
        }
        if (old_pool != VK_NULL_HANDLE && d.destroy_command_pool != nullptr) {
            d.destroy_command_pool(d.device, old_pool, nullptr);
        }
    }

    VkQueue submit_queue =
        (q_family == pool_family || d.queue == VK_NULL_HANDLE) ? queue : d.queue;

    if (!is_virtual || d.begin_command_buffer == nullptr || d.end_command_buffer == nullptr ||
        d.cmd_pipeline_barrier == nullptr || d.cmd_blit_image == nullptr ||
        d.queue_submit == nullptr || slot_copy.cmd == VK_NULL_HANDLE) {
        // Not a virtual swapchain (render_scale=1.0 or no blit path): the Insert menu still owns
        // vkQueuePresentKHR and draws over the real image.
        return Overlay::Present(queue, info, d.queue_present);
    }

    if (d.reset_command_buffer != nullptr) {
        d.reset_command_buffer(slot_copy.cmd, 0);
    }
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    d.begin_command_buffer(slot_copy.cmd, &begin_info);

    VkImageMemoryBarrier pre_barriers[2]{};
    pre_barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre_barriers[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    pre_barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre_barriers[0].oldLayout = virt_old_layout;
    pre_barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre_barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre_barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre_barriers[0].image = slot_copy.virtual_image;
    pre_barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre_barriers[1].srcAccessMask = 0;
    pre_barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre_barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    pre_barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre_barriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre_barriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre_barriers[1].image = slot_copy.real_image;
    pre_barriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    d.cmd_pipeline_barrier(slot_copy.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                           pre_barriers);

    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[0] = {0, 0, 0};
    blit.srcOffsets[1] = {static_cast<int32_t>(render_w), static_cast<int32_t>(render_h), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[0] = {0, 0, 0};
    blit.dstOffsets[1] = {static_cast<int32_t>(display_w), static_cast<int32_t>(display_h), 1};
    d.cmd_blit_image(slot_copy.cmd, slot_copy.virtual_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     slot_copy.real_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                     VK_FILTER_LINEAR);

    VkImageMemoryBarrier post_barriers[2]{};
    // The virtual image must not stay in TRANSFER_SRC_OPTIMAL while the application thinks it is
    // in the layout it transitioned to before present; restore the tracked layout so the next
    // frame's oldLayout matches (VUID-vkCmdPipelineBarrier-oldLayout).
    const VkImageLayout virt_restore_layout = virt_old_layout != VK_IMAGE_LAYOUT_UNDEFINED
                                                  ? virt_old_layout
                                                  : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    post_barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    post_barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post_barriers[0].dstAccessMask = 0;
    post_barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post_barriers[0].newLayout = virt_restore_layout;
    post_barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post_barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post_barriers[0].image = slot_copy.virtual_image;
    post_barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    post_barriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    post_barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_barriers[1].dstAccessMask = 0;
    post_barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post_barriers[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    post_barriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post_barriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post_barriers[1].image = slot_copy.real_image;
    post_barriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    d.cmd_pipeline_barrier(slot_copy.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2,
                           post_barriers);
    d.end_command_buffer(slot_copy.cmd);

    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.virtual_image_layouts.find(slot_copy.virtual_image);
        if (it != state.virtual_image_layouts.end()) {
            it->second = virt_restore_layout;
        }
    }

    // Record the swapchain_upscale contract in the catalog when active.
    Frames::FrameInterceptInput contract_input;
    contract_input.valid = true;
    contract_input.is_dispatch = true;
    contract_input.frame = Frames::CurrentFrame();
    contract_input.width = display_w;
    contract_input.height = display_h;
    contract_input.swapchain_width = display_w;
    contract_input.swapchain_height = display_h;
    contract_input.command_buffer = slot_copy.cmd;
    contract_input.owner_command_buffer = slot_copy.cmd;
    contract_input.device = Frames::DeviceInfoOf(queue);
    contract_input.roles.push_back(
        RoleVerdict{"swapchain_upscale", 1.0f, {"virtual swapchain upscale before present"}});
    Frames::FrameImage virt_slot;
    virt_slot.image = slot_copy.virtual_image;
    virt_slot.view = slot_copy.virtual_view;
    virt_slot.format = format;
    virt_slot.width = render_w;
    virt_slot.height = render_h;
    virt_slot.layout = virt_old_layout;
    Frames::FrameImage real_slot;
    real_slot.image = slot_copy.real_image;
    real_slot.view = slot_copy.real_view;
    real_slot.format = format;
    real_slot.width = display_w;
    real_slot.height = display_h;
    real_slot.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    contract_input.sampled.push_back(virt_slot);
    contract_input.storage.push_back(real_slot);
    FramePipeline::Intercept(contract_input);

    std::vector<VkPipelineStageFlags> wait_stages(info->waitSemaphoreCount,
                                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = info->waitSemaphoreCount;
    submit.pWaitSemaphores = info->pWaitSemaphores;
    submit.pWaitDstStageMask = wait_stages.empty() ? nullptr : wait_stages.data();
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &slot_copy.cmd;
    // Always signal slot_copy.semaphore so vkQueuePresentKHR waits for the blit and transition to
    // PRESENT_SRC_KHR, even when info->waitSemaphoreCount == 0.
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &slot_copy.semaphore;

    if (d.queue_submit(submit_queue, 1, &submit, slot_copy.fence) == VK_SUCCESS) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.swapchains.find(target_swapchain);
        if (it != state.swapchains.end() && img_index < it->second.slots.size()) {
            it->second.slots[img_index].fence_submitted = true;
        }
    } else {
        // The upscale was never recorded on the queue, so the layer's semaphore stays unsignaled;
        // presenting while waiting on it would hang. Fall back to the application's own semaphores
        // and undo the layout bookkeeping.
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.virtual_image_layouts.find(slot_copy.virtual_image);
        if (it != state.virtual_image_layouts.end()) {
            it->second = virt_old_layout;
        }
        return d.queue_present(queue, info);
    }

    Log("bine-shader-mods: swapchain_upscale: presented frame %llu (%ux%u -> %ux%u)\n",
        static_cast<unsigned long long>(frame_num), render_w, render_h, display_w, display_h);

    VkPresentInfoKHR modified_present = *info;
    modified_present.waitSemaphoreCount = 1;
    modified_present.pWaitSemaphores = &slot_copy.semaphore;
    // The real image is already in PRESENT_SRC_KHR here. The overlay submits its own command
    // buffer waiting on the blit semaphore and presents with its own semaphore.
    return Overlay::PresentImage(queue, &modified_present, slot_copy.real_image, format,
                                 display_w, display_h, real_usage, target_swapchain,
                                 d.queue_present);
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    std::vector<SwapchainRecord> to_destroy;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        for (auto it = state.swapchains.begin(); it != state.swapchains.end();) {
            if (it->second.device == device) {
                for (const VirtualImageSlot& slot : it->second.slots) {
                    state.virtual_image_extents.erase(slot.virtual_image);
                    state.virtual_image_layouts.erase(slot.virtual_image);
                    EraseViewsForImageLocked(state, slot.virtual_image);
                }
                to_destroy.push_back(std::move(it->second));
                it = state.swapchains.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = state.commands.begin(); it != state.commands.end();) {
            if (it->second.device == device) {
                for (auto& p : state.command_pool_buffers) {
                    p.second.erase(it->first);
                }
                it = state.commands.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = state.command_pool_buffers.begin();
             it != state.command_pool_buffers.end();) {
            if (it->second.empty()) {
                it = state.command_pool_buffers.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (SwapchainRecord& rec : to_destroy) {
        DestroySwapchainRecord(&rec);
    }
}

void Reset() {
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.swapchains.clear();
    state.virtual_image_extents.clear();
    state.virtual_image_layouts.clear();
    state.view_to_image.clear();
    state.render_pass_final_layouts.clear();
    state.commands.clear();
    state.command_pool_buffers.clear();
    state.queue_families.clear();
    state.presented_frames = 0;
}

} // namespace BineShaderMods::SwapchainUpscale
