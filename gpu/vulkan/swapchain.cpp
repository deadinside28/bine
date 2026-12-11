// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/swapchain.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

#include "bine/base.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Vulkan {

namespace {

constexpr vk::SurfaceFormatKHR kHdr10PqFormat{
    vk::Format::eA2B10G10R10UnormPack32,
    vk::ColorSpaceKHR::eHdr10St2084EXT,
};

struct ScopedQueueCallbackLock {
    const BineVkSwapchainConfig& cfg;
    ScopedQueueCallbackLock(const BineVkSwapchainConfig& c, const char* reason) noexcept : cfg{c} {
        if (cfg.lock_queue != nullptr) {
            cfg.lock_queue(cfg.user_data, reason);
        }
    }
    ~ScopedQueueCallbackLock() {
        if (cfg.unlock_queue != nullptr) {
            cfg.unlock_queue(cfg.user_data);
        }
    }
    ScopedQueueCallbackLock(const ScopedQueueCallbackLock&) = delete;
    ScopedQueueCallbackLock& operator=(const ScopedQueueCallbackLock&) = delete;
};

[[nodiscard]] inline u64 NowSteadyNs() noexcept {
    using namespace std::chrono;
    return static_cast<u64>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

[[nodiscard]] vk::PresentModeKHR ParsePresentModeName(std::string_view setting) {
    struct ModeEntry {
        std::string_view name;
        vk::PresentModeKHR mode;
    };
    constexpr std::array<ModeEntry, 4> kModes = {{
        {"Fifo", vk::PresentModeKHR::eFifo},
        {"Immediate", vk::PresentModeKHR::eImmediate},
        {"FifoRelaxed", vk::PresentModeKHR::eFifoRelaxed},
        {"Mailbox", vk::PresentModeKHR::eMailbox},
    }};
    for (const auto& entry : kModes) {
        if (entry.name == setting) {
            return entry.mode;
        }
    }
    LOG_ERROR(Render_Vulkan, "Unknown present mode {}, using Mailbox", setting);
    return vk::PresentModeKHR::eMailbox;
}

[[nodiscard]] vk::ImageView CreateSwapchainView(vk::Device device, vk::Image img, vk::Format fmt) {
    vk::ImageViewCreateInfo ci{};
    ci.image = img;
    ci.viewType = vk::ImageViewType::e2D;
    ci.format = fmt;
    ci.subresourceRange =
        vk::ImageSubresourceRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    return Check<"create swapchain view">(device.createImageView(ci));
}

} // namespace

Swapchain::Swapchain(const Instance& vk_instance, const BineVkSwapchainConfig& config)
    : instance{vk_instance}, config_{config} {
    if (config_.present_mode_name != nullptr) {
        present_mode_name_storage_ = config_.present_mode_name;
        config_.present_mode_name = present_mode_name_storage_.c_str();
    }
    bine_vk_swapchain_state_init(&state_);
    if (config_.create_surface != nullptr) {
        BineGpuVkSurfaceKHR raw_surf = VK_NULL_HANDLE;
        const int32_t rc = config_.create_surface(
            static_cast<BineGpuVkInstance>(static_cast<VkInstance>(instance.GetInstance())),
            config_.user_data, &raw_surf);
        BINE_VK_ASSERT_MSG(rc == 0 && raw_surf != VK_NULL_HANDLE,
                           "swapchain create_surface callback failed ({})", rc);
        surface = vk::SurfaceKHR{static_cast<VkSurfaceKHR>(raw_surf)};
    } else {
        surface = CreateSurface(instance.GetInstance(), config_.surface_desc);
    }
    ChooseFormat();
    ChoosePresentMode();
    Create(config_.initial_width, config_.initial_height);
}

Swapchain::~Swapchain() {
    DestroyResources();
    if (swapchain) {
        if (config_.on_swapchain_destroying != nullptr) {
            config_.on_swapchain_destroying(
                config_.user_data,
                static_cast<BineGpuVkSwapchainKHR>(static_cast<VkSwapchainKHR>(swapchain)));
        }
        instance.GetDevice().destroySwapchainKHR(swapchain);
    }
    if (surface) {
        instance.GetInstance().destroySurfaceKHR(surface);
    }
}

void Swapchain::SyncState() noexcept {
    state_.surface = static_cast<BineGpuVkSurfaceKHR>(static_cast<VkSurfaceKHR>(surface));
    state_.swapchain = static_cast<BineGpuVkSwapchainKHR>(static_cast<VkSwapchainKHR>(swapchain));
    state_.current_image =
        (image_index < images.size())
            ? static_cast<BineGpuVkImage>(static_cast<VkImage>(images[image_index]))
            : static_cast<BineGpuVkImage>(VK_NULL_HANDLE);
    state_.current_image_view =
        (image_index < views.size())
            ? static_cast<BineGpuVkImageView>(static_cast<VkImageView>(views[image_index]))
            : static_cast<BineGpuVkImageView>(VK_NULL_HANDLE);
    state_.current_acquired_semaphore =
        (frame_index < acquired.size())
            ? static_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(acquired[frame_index]))
            : static_cast<BineGpuVkSemaphore>(VK_NULL_HANDLE);
    state_.current_present_ready_semaphore =
        (image_index < present_ready.size())
            ? static_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(present_ready[image_index]))
            : static_cast<BineGpuVkSemaphore>(VK_NULL_HANDLE);
    state_.width = width;
    state_.height = height;
    state_.extent_width = extent.width;
    state_.extent_height = extent.height;
    state_.sdr_format = static_cast<u32>(sdr_format.format);
    state_.sdr_color_space = static_cast<u32>(sdr_format.colorSpace);
    state_.present_mode = static_cast<u32>(present_mode);
    state_.image_count = image_count;
    state_.image_index = image_index;
    state_.frame_index = frame_index;
    state_.is_presentable = (swapchain && !zero_extent) ? 1u : 0u;
    state_.supports_hdr = supports_hdr ? 1u : 0u;
    state_.use_hdr = use_hdr ? 1u : 0u;
    state_.needs_recreation = needs_recreation ? 1u : 0u;
}

void Swapchain::ChooseFormat() {
    const auto surface_formats =
        Check<"query surface formats">(instance.GetPhysicalDevice().getSurfaceFormatsKHR(surface));
    supports_hdr =
        (config_.hdr_allowed != 0u) && (std::ranges::find(surface_formats, kHdr10PqFormat) != std::ranges::end(surface_formats));

    if (surface_formats.size() == 1 && surface_formats[0].format == vk::Format::eUndefined) {
        sdr_format =
            vk::SurfaceFormatKHR{vk::Format::eR8G8B8A8Unorm, vk::ColorSpaceKHR::eSrgbNonlinear};
        return;
    }
    const auto match = std::ranges::find_if(surface_formats, [](const vk::SurfaceFormatKHR& sf) {
        return sf.format == vk::Format::eR8G8B8A8Unorm || sf.format == vk::Format::eB8G8R8A8Unorm;
    });
    BINE_VK_ASSERT_MSG(match != surface_formats.end(),
                       "the surface has no RGBA8 or BGRA8 format");
    sdr_format = *match;
}

void Swapchain::ChoosePresentMode() {
    const auto [res, available] = instance.GetPhysicalDevice().getSurfacePresentModesKHR(surface);
    if (config_.present_mode_name != nullptr && *config_.present_mode_name != '\0') {
        present_mode = ParsePresentModeName(config_.present_mode_name);
    } else if (config_.requested_present_mode != BINE_VK_PRESENT_MODE_AUTO) {
        present_mode = static_cast<vk::PresentModeKHR>(config_.requested_present_mode);
    } else {
        const char* env_mode = bine_env_get(instance.GetEnvOps(), "BB_PRESENT_MODE");
        present_mode = ParsePresentModeName(env_mode != nullptr ? env_mode : "Mailbox");
    }
#ifdef _WIN32
    const bool keep_nv_mailbox =
        config_.nvidia_mailbox_override == BINE_VK_TRISTATE_ON ||
        (config_.nvidia_mailbox_override == BINE_VK_TRISTATE_AUTO &&
         bine_env_get(instance.GetEnvOps(), "BB_NVIDIA_MAILBOX") != nullptr);
    if (present_mode == vk::PresentModeKHR::eMailbox && instance.GetVendorID() == 0x10DE &&
        !keep_nv_mailbox) {
        std::printf("Swapchain: Mailbox -> FIFO on NVIDIA (Windows: Mailbox shows frames in "
                    "bursts; BB_NVIDIA_MAILBOX=1 keeps it)\n");
        present_mode = vk::PresentModeKHR::eFifo;
    }
#endif
    if (res == vk::Result::eSuccess && (std::ranges::find(available, present_mode) != std::ranges::end(available))) {
        return;
    }
    const bool use_mailbox = (res == vk::Result::eSuccess) &&
                             (present_mode == vk::PresentModeKHR::eFifoRelaxed) &&
                             (std::ranges::find(available, vk::PresentModeKHR::eMailbox) != std::ranges::end(available));
    const auto chosen_fallback =
        use_mailbox ? vk::PresentModeKHR::eMailbox : vk::PresentModeKHR::eFifo;
    LOG_WARNING(Render_Vulkan, "Present mode {} is not supported, using {}",
                vk::to_string(present_mode), vk::to_string(chosen_fallback));
    present_mode = chosen_fallback;
}

void Swapchain::QuerySurface() {
    const auto caps = Check<"query surface capabilities">(
        instance.GetPhysicalDevice().getSurfaceCapabilitiesKHR(surface));
    if (caps.currentExtent.width == std::numeric_limits<u32>::max()) {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    } else {
        extent = caps.currentExtent;
    }

    u32 requested_images = config_.requested_image_count;
    if (requested_images == 0u) {
        const s64 env_imgs = bine_env_int(instance.GetEnvOps(), "BB_SWAPCHAIN_IMAGES", 0ll);
        if (env_imgs > 0) {
            requested_images = static_cast<u32>(env_imgs);
        }
    }
    image_count = requested_images != 0u ? std::max(requested_images, caps.minImageCount)
                                         : (caps.minImageCount + 1u);
    if (caps.maxImageCount > 0u) {
        image_count = std::min(image_count, caps.maxImageCount);
    }

    transform = (caps.supportedTransforms & vk::SurfaceTransformFlagBitsKHR::eIdentity)
                    ? vk::SurfaceTransformFlagBitsKHR::eIdentity
                    : caps.currentTransform;
    composite_alpha = (caps.supportedCompositeAlpha & vk::CompositeAlphaFlagBitsKHR::eOpaque)
                          ? vk::CompositeAlphaFlagBitsKHR::eOpaque
                          : vk::CompositeAlphaFlagBitsKHR::eInherit;
}

void Swapchain::Create(u32 new_width, u32 new_height) {
    width = new_width;
    height = new_height;
    needs_recreation = false;

    QuerySurface();
    zero_extent = (extent.width == 0u || extent.height == 0u);
    if (zero_extent) {
        needs_recreation = true;
        SyncState();
        return;
    }

    DestroyResources();
    const vk::Device dev = instance.GetDevice();
    const std::array queue_families = {instance.GetGraphicsQueueFamilyIndex(),
                                       instance.GetPresentQueueFamilyIndex()};
    const bool single_queue = (queue_families[0] == queue_families[1]);
    const vk::SurfaceFormatKHR active_fmt = use_hdr ? kHdr10PqFormat : sdr_format;
    const vk::SwapchainKHR retired = swapchain;

    vk::SwapchainLatencyCreateInfoNV nv_latency{};
    nv_latency.latencyModeEnable = VK_TRUE;

    vk::SwapchainCreateInfoKHR sc_ci{};
    sc_ci.pNext = instance.HasLowLatency() ? &nv_latency : nullptr;
    sc_ci.surface = surface;
    sc_ci.minImageCount = image_count;
    sc_ci.imageFormat = active_fmt.format;
    sc_ci.imageColorSpace = active_fmt.colorSpace;
    sc_ci.imageExtent = extent;
    sc_ci.imageArrayLayers = 1u;
    sc_ci.imageUsage = vk::ImageUsageFlagBits::eColorAttachment |
                       vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
    sc_ci.imageSharingMode =
        single_queue ? vk::SharingMode::eExclusive : vk::SharingMode::eConcurrent;
    sc_ci.queueFamilyIndexCount = single_queue ? 1u : 2u;
    sc_ci.pQueueFamilyIndices = queue_families.data();
    sc_ci.preTransform = transform;
    sc_ci.compositeAlpha = composite_alpha;
    sc_ci.presentMode = present_mode;
    sc_ci.clipped = VK_TRUE;
    sc_ci.oldSwapchain = retired;

    swapchain = Check<"create swapchain">(dev.createSwapchainKHR(sc_ci));
    if (retired) {
        if (config_.on_swapchain_destroying != nullptr) {
            config_.on_swapchain_destroying(
                config_.user_data,
                static_cast<BineGpuVkSwapchainKHR>(static_cast<VkSwapchainKHR>(retired)));
        }
        dev.destroySwapchainKHR(retired);
    }
    if (config_.on_swapchain_created != nullptr) {
        config_.on_swapchain_created(
            config_.user_data,
            static_cast<BineGpuVkSwapchainKHR>(static_cast<VkSwapchainKHR>(swapchain)));
    }

    images = Check<"get swapchain images">(dev.getSwapchainImagesKHR(swapchain));
    image_count = static_cast<u32>(images.size());

    static vk::PresentModeKHR last_mode{};
    static u32 last_count = 0;
    if (last_mode != present_mode || last_count != image_count) {
        last_mode = present_mode;
        last_count = image_count;
        std::printf("Swapchain: %s, %u images, %ux%u\n", vk::to_string(present_mode).c_str(),
                    image_count, extent.width, extent.height);
    }

    const u32 acquire_count = image_count + 1u;
    views.resize(image_count);
    acquired.resize(acquire_count);
    acquire_fences.resize(acquire_count);
    acquire_fence_pending.assign(acquire_count, 0u);
    present_ready.resize(image_count);
    for (u32 idx = 0; idx < image_count; ++idx) {
        views[idx] = CreateSwapchainView(dev, images[idx], active_fmt.format);
        present_ready[idx] = Check<"create swapchain semaphore">(dev.createSemaphore({}));
        SetObjectName(dev, images[idx], "swapchain image {}", idx);
        SetObjectName(dev, views[idx], "swapchain view {}", idx);
        SetObjectName(dev, present_ready[idx], "swapchain present ready {}", idx);
    }
    for (u32 idx = 0; idx < acquire_count; ++idx) {
        acquired[idx] = Check<"create swapchain semaphore">(dev.createSemaphore({}));
        acquire_fences[idx] = Check<"create swapchain acquire fence">(dev.createFence({}));
        SetObjectName(dev, acquired[idx], "swapchain acquired {}", idx);
        SetObjectName(dev, acquire_fences[idx], "swapchain acquire fence {}", idx);
    }
    frame_index = 0;
    image_index = 0;
    SyncState();
}

void Swapchain::DestroyResources() {
    const vk::Device dev = instance.GetDevice();
    vk::Result wait_res = vk::Result::eSuccess;
    {
        ScopedQueueCallbackLock queue_guard{config_, "swapchain.waitIdle"};
        wait_res = dev.waitIdle();
    }
    if (wait_res != vk::Result::eSuccess) {
        LOG_WARNING(Render_Vulkan, "Device idle wait before swapchain changes: {}",
                    vk::to_string(wait_res));
    }
    for (const vk::ImageView view : views) {
        dev.destroyImageView(view);
    }
    for (const vk::Semaphore sem : acquired) {
        dev.destroySemaphore(sem);
    }
    for (const vk::Fence fence : acquire_fences) {
        dev.destroyFence(fence);
    }
    for (const vk::Semaphore sem : present_ready) {
        dev.destroySemaphore(sem);
    }
    views.clear();
    acquired.clear();
    acquire_fences.clear();
    acquire_fence_pending.clear();
    present_ready.clear();
}

void Swapchain::Recreate(u32 new_width, u32 new_height) {
    LOG_DEBUG(Render_Vulkan, "Recreating the swapchain: {}x{}, HDR {}", new_width, new_height,
              use_hdr);
    Create(new_width, new_height);
}

void Swapchain::SetHDR(bool enable_hdr) {
    if (use_hdr == enable_hdr) {
        return;
    }
    use_hdr = enable_hdr;
    Recreate(width, height);
}

bool Swapchain::AcquireNextImage() {
    const vk::Device dev = instance.GetDevice();
    if (frame_index < acquire_fence_pending.size() && acquire_fence_pending[frame_index] != 0u) {
        while (true) {
            const vk::Result wait_res = dev.waitForFences(
                acquire_fences[frame_index], VK_TRUE, std::numeric_limits<u64>::max());
            if (wait_res == vk::Result::eSuccess) {
                break;
            }
            if (wait_res != vk::Result::eTimeout) {
                Check<"wait for swapchain acquire fence">(wait_res,
                                                          instance.GetDeviceLostCallback(),
                                                          instance.GetCallbackUserData());
                break;
            }
        }
        Check<"reset swapchain acquire fence">(dev.resetFences(acquire_fences[frame_index]),
                                               instance.GetDeviceLostCallback(),
                                               instance.GetCallbackUserData());
        acquire_fence_pending[frame_index] = 0u;
    }
    const bool trace_lat = config_.on_wsi_latency_ns != nullptr;
    const u64 acq_t0 = trace_lat ? NowSteadyNs() : 0ull;
    const vk::Fence acq_fence =
        frame_index < acquire_fences.size() ? acquire_fences[frame_index] : vk::Fence{};
    const vk::Result res = dev.acquireNextImageKHR(
        swapchain, std::numeric_limits<u64>::max(), acquired[frame_index], acq_fence,
        &image_index);
    if ((res == vk::Result::eSuccess || res == vk::Result::eSuboptimalKHR) &&
        frame_index < acquire_fence_pending.size()) {
        acquire_fence_pending[frame_index] = 1u;
    }
    if (trace_lat) [[unlikely]] {
        const u64 acq_t1 = NowSteadyNs();
        if (acq_t1 >= acq_t0) {
            config_.on_wsi_latency_ns(config_.user_data, BINE_VK_WSI_LATENCY_ACQUIRE,
                                      acq_t1 - acq_t0);
        }
    }
    if (res == vk::Result::eSuboptimalKHR || res == vk::Result::eErrorSurfaceLostKHR ||
        res == vk::Result::eErrorOutOfDateKHR || res == vk::Result::eErrorUnknown) {
        needs_recreation = true;
    } else if (res != vk::Result::eSuccess) {
        Check<"acquire a swapchain image">(res, instance.GetDeviceLostCallback(),
                                           instance.GetCallbackUserData());
    }
    SyncState();
    return !needs_recreation;
}

bool Swapchain::Present(u64 present_id) {
    vk::PresentIdKHR id_ext{};
    id_ext.swapchainCount = 1u;
    id_ext.pPresentIds = &present_id;

    const bool attach_id =
        (present_id != 0ull) && instance.HasPresentId() && instance.HasLowLatency();

    vk::PresentInfoKHR present_ci{};
    present_ci.pNext = attach_id ? &id_ext : nullptr;
    present_ci.waitSemaphoreCount = 1u;
    present_ci.pWaitSemaphores = &present_ready[image_index];
    present_ci.swapchainCount = 1u;
    present_ci.pSwapchains = &swapchain;
    present_ci.pImageIndices = &image_index;

    const bool measure_ns =
        (config_.on_wsi_latency_ns != nullptr) || (config_.on_present_timeline != nullptr);
    const u64 pres_t0 = measure_ns ? NowSteadyNs() : 0ull;
    vk::Result res = vk::Result::eSuccess;
    {
        ScopedQueueCallbackLock queue_guard{config_, "swapchain.present"};
        res = instance.GetPresentQueue().presentKHR(present_ci);
    }
    if (measure_ns) {
        const u64 pres_t1 = NowSteadyNs();
        const u64 elapsed = pres_t1 >= pres_t0 ? (pres_t1 - pres_t0) : 0ull;
        if (config_.on_wsi_latency_ns != nullptr) {
            config_.on_wsi_latency_ns(config_.user_data, BINE_VK_WSI_LATENCY_PRESENT, elapsed);
        }
        if (config_.on_present_timeline != nullptr) {
            config_.on_present_timeline(config_.user_data, elapsed);
        }
    }

    if (res == vk::Result::eErrorOutOfDateKHR || res == vk::Result::eSuboptimalKHR) {
        needs_recreation = true;
    } else {
        Check<"present">(res, instance.GetDeviceLostCallback(), instance.GetCallbackUserData());
    }
    const u32 slot_count = !acquired.empty() ? static_cast<u32>(acquired.size()) : image_count;
    frame_index = slot_count != 0u ? ((frame_index + 1u) % slot_count) : 0u;
    SyncState();
    return !needs_recreation;
}

} // namespace BineCore::Vulkan
