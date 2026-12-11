#include <X11/Xlib.h>
#define VK_USE_PLATFORM_XLIB_KHR
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <thread>
#include <vector>

#define VK_CHECK(x)                                                                                \
    do {                                                                                           \
        VkResult r_ = (x);                                                                         \
        if (r_ != VK_SUCCESS && r_ != VK_SUBOPTIMAL_KHR) {                                         \
            std::fprintf(stderr, "VK_CHECK failed %s:%d -> %d\n", __FILE__, __LINE__, (int)r_);    \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static std::vector<uint32_t> ReadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Cannot open %s\n", path);
        std::exit(1);
    }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> w(sz / 4);
    f.read(reinterpret_cast<char*>(w.data()), (std::streamsize)sz);
    return w;
}

static uint32_t FindMem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                        VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <scene.vert.spv> <scene.frag.spv> <ui.vert.spv> <ui.frag.spv>\n",
                     argv[0]);
        return 2;
    }
    using EnterFn = void (*)();
    using CountFn = unsigned long (*)();
    auto enter_present = reinterpret_cast<EnterFn>(dlsym(RTLD_DEFAULT, "bine_bench_enter_present"));
    auto leave_present = reinterpret_cast<EnterFn>(dlsym(RTLD_DEFAULT, "bine_bench_leave_present"));
    auto total_xqk = reinterpret_cast<CountFn>(dlsym(RTLD_DEFAULT, "bine_bench_total_xquerykeymap"));
    auto present_xqk =
        reinterpret_cast<CountFn>(dlsym(RTLD_DEFAULT, "bine_bench_present_xquerykeymap"));

    VkApplicationInfo app{};


    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "test_layer_perf";
    app.apiVersion = VK_API_VERSION_1_3;

    uint32_t iext_count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &iext_count, nullptr);
    std::vector<VkExtensionProperties> iexts(iext_count);
    vkEnumerateInstanceExtensionProperties(nullptr, &iext_count, iexts.data());
    bool have_headless = false, have_xlib = false;
    for (const auto& e : iexts) {
        if (std::strcmp(e.extensionName, "VK_EXT_headless_surface") == 0) have_headless = true;
        if (std::strcmp(e.extensionName, "VK_KHR_xlib_surface") == 0) have_xlib = true;
    }
    std::vector<const char*> inst_exts = {VK_KHR_SURFACE_EXTENSION_NAME};
    // Prefer Xlib surface when DISPLAY names a server so the overlay input worker activates.
    const char* display = std::getenv("DISPLAY");
    if (have_xlib && display != nullptr && display[0] != '\0') {
        inst_exts.push_back("VK_KHR_xlib_surface");
    } else if (have_headless) {
        inst_exts.push_back("VK_EXT_headless_surface");
    } else if (have_xlib) {
        inst_exts.push_back("VK_KHR_xlib_surface");
    }

    VkInstanceCreateInfo ici{};


    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = (uint32_t)inst_exts.size();
    ici.ppEnabledExtensionNames = inst_exts.data();
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Display* x_dpy = nullptr;
    Window x_win = 0;
    const bool use_xlib = (std::strcmp(inst_exts.back(), "VK_KHR_xlib_surface") == 0);
    if (!use_xlib) {
        auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
        VkHeadlessSurfaceCreateInfoEXT sci{};

        sci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
        VK_CHECK(create_headless(instance, &sci, nullptr, &surface));
    } else {
        x_dpy = XOpenDisplay(nullptr);
        if (!x_dpy) { std::fprintf(stderr, "XOpenDisplay failed\n"); std::exit(1); }
        x_win = XCreateSimpleWindow(x_dpy, DefaultRootWindow(x_dpy), 0, 0, 1280, 720, 0, 0, 0);
        XMapWindow(x_dpy, x_win);
        XFlush(x_dpy);
        auto create_xlib = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR>(
            vkGetInstanceProcAddr(instance, "vkCreateXlibSurfaceKHR"));
        VkXlibSurfaceCreateInfoKHR xsci{};

        xsci.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
        xsci.dpy = x_dpy;
        xsci.window = x_win;
        VK_CHECK(create_xlib(instance, &xsci, nullptr, &surface));
    }

    uint32_t gpu_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr));
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data()));
    VkPhysicalDevice phys = gpus[0];

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qf = i;
            break;
        }
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> dev_ext_props(ext_count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, dev_ext_props.data());
    bool has_push_desc = false;
    for (const auto& e : dev_ext_props) {
        if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) {
            has_push_desc = true;
        }
    }

    std::vector<const char*> dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (has_push_desc) dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

    VkPhysicalDeviceVulkan13Features vk13{};


    vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.dynamicRendering = VK_TRUE;
    vk13.synchronization2 = VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};

    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};


    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &vk13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.data();
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    // Direct GDPA dispatch pointers (how DXVK/VKD3D dispatch without loader trampolines)
    auto gdpa_bind_pipe =
        reinterpret_cast<PFN_vkCmdBindPipeline>(vkGetDeviceProcAddr(dev, "vkCmdBindPipeline"));
    auto gdpa_draw_idx =
        reinterpret_cast<PFN_vkCmdDrawIndexed>(vkGetDeviceProcAddr(dev, "vkCmdDrawIndexed"));
    auto gdpa_set_vp =
        reinterpret_cast<PFN_vkCmdSetViewport>(vkGetDeviceProcAddr(dev, "vkCmdSetViewport"));
    auto gdpa_set_sc =
        reinterpret_cast<PFN_vkCmdSetScissor>(vkGetDeviceProcAddr(dev, "vkCmdSetScissor"));
    auto gdpa_push_const =
        reinterpret_cast<PFN_vkCmdPushConstants>(vkGetDeviceProcAddr(dev, "vkCmdPushConstants"));
    auto gdpa_bind_dset = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(
        vkGetDeviceProcAddr(dev, "vkCmdBindDescriptorSets"));
    auto gdpa_push_desc_tmpl = reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(
        vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetWithTemplateKHR"));
    auto gdpa_upd_tmpl = reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
        vkGetDeviceProcAddr(dev, "vkUpdateDescriptorSetWithTemplate"));
    auto gdpa_upd_sets = reinterpret_cast<PFN_vkUpdateDescriptorSets>(
        vkGetDeviceProcAddr(dev, "vkUpdateDescriptorSets"));
    auto gdpa_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
        vkGetDeviceProcAddr(dev, "vkCmdPipelineBarrier"));

    constexpr uint32_t kW = 1280, kH = 720;
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
    VkSwapchainCreateInfoKHR swci{};

    swci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    swci.surface = surface;
    swci.minImageCount = std::max(2u, caps.minImageCount);
    swci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    swci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    swci.imageExtent = {kW, kH};
    swci.imageArrayLayers = 1;
    swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    swci.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci, nullptr, &swapchain));

    uint32_t sw_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_count, nullptr));
    std::vector<VkImage> sw_imgs(sw_count);
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_count, sw_imgs.data()));
    std::vector<VkImageView> sw_views(sw_count);
    for (uint32_t i = 0; i < sw_count; ++i) {
        VkImageViewCreateInfo ivci{};

        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = sw_imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &sw_views[i]));
    }

    auto make_img = [&](VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                        uint32_t w, uint32_t h, VkImage* out_i, VkDeviceMemory* out_m,
                        VkImageView* out_v) {
        VkImageCreateInfo ici2{};

        ici2.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici2.imageType = VK_IMAGE_TYPE_2D;
        ici2.format = fmt;
        ici2.extent = {w, h, 1};
        ici2.mipLevels = 1;
        ici2.arrayLayers = 1;
        ici2.samples = VK_SAMPLE_COUNT_1_BIT;
        ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici2.usage = usage;
        VK_CHECK(vkCreateImage(dev, &ici2, nullptr, out_i));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, *out_i, &mr);
        VkMemoryAllocateInfo mai{};

        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = FindMem(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_m));
        VK_CHECK(vkBindImageMemory(dev, *out_i, *out_m, 0));
        VkImageViewCreateInfo vci{};

        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = *out_i;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {aspect, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &vci, nullptr, out_v));
        return 0;
    };

    VkImage scene_col = VK_NULL_HANDLE, scene_dep = VK_NULL_HANDLE, tex_img = VK_NULL_HANDLE;
    VkDeviceMemory scene_col_m = VK_NULL_HANDLE, scene_dep_m = VK_NULL_HANDLE, tex_m = VK_NULL_HANDLE;
    VkImageView scene_col_v = VK_NULL_HANDLE, scene_dep_v = VK_NULL_HANDLE, tex_v = VK_NULL_HANDLE;
    make_img(VK_FORMAT_R16G16B16A16_SFLOAT,
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
             VK_IMAGE_ASPECT_COLOR_BIT, kW, kH, &scene_col, &scene_col_m, &scene_col_v);
    make_img(VK_FORMAT_D32_SFLOAT,
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
             VK_IMAGE_ASPECT_DEPTH_BIT, kW, kH, &scene_dep, &scene_dep_m, &scene_dep_v);
    make_img(VK_FORMAT_R8G8B8A8_UNORM,
             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
             VK_IMAGE_ASPECT_COLOR_BIT, 64, 64, &tex_img, &tex_m, &tex_v);

    VkSamplerCreateInfo samp_ci{};


    samp_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samp_ci.magFilter = VK_FILTER_LINEAR;
    samp_ci.minFilter = VK_FILTER_LINEAR;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &samp_ci, nullptr, &sampler));

    auto make_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkBuffer* b, VkDeviceMemory* m,
                        void** ptr) {
        VkBufferCreateInfo bci{};

        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = usage;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, b));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, *b, &mr);
        VkMemoryAllocateInfo mai{};

        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = FindMem(
            mem_props, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, m));
        VK_CHECK(vkBindBufferMemory(dev, *b, *m, 0));
        if (ptr) VK_CHECK(vkMapMemory(dev, *m, 0, sz, 0, ptr));
        return 0;
    };

    VkBuffer ubo_buf = VK_NULL_HANDLE, idx_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE, idx_mem = VK_NULL_HANDLE;
    void* ubo_ptr = nullptr;
    void* idx_ptr = nullptr;
    make_buf(1024, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo_buf, &ubo_mem, &ubo_ptr);
    make_buf(64, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &idx_buf, &idx_mem, &idx_ptr);

    float cam_data[64] = {};
    cam_data[0] = 1.0f; cam_data[5] = 1.0f; cam_data[10] = 1.0f; cam_data[15] = 1.0f;
    cam_data[16 + 0] = 1.3f;
    cam_data[16 + 5] = 2.3f;
    cam_data[16 + 10] = -1.001f;
    cam_data[16 + 11] = -1.0f;
    cam_data[16 + 14] = -0.2f;
    std::memcpy(ubo_ptr, cam_data, sizeof(cam_data));
    uint16_t indices[3] = {0, 1, 2};
    std::memcpy(idx_ptr, indices, sizeof(indices));

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[1] = {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl_ci{};

    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 2;
    dsl_ci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &dsl));

    VkDescriptorSetLayout push_dsl = VK_NULL_HANDLE;
    if (has_push_desc && gdpa_push_desc_tmpl) {
        VkDescriptorSetLayoutCreateInfo pdsl_ci = dsl_ci;
        pdsl_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &pdsl_ci, nullptr, &push_dsl));
    }

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
    };
    VkDescriptorPoolCreateInfo dpci{};

    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 8;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = pool_sizes;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{};

    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    struct TemplateData {
        VkDescriptorImageInfo img;
        VkDescriptorBufferInfo ubo;
    } tmpl_data{
        {sampler, tex_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {ubo_buf, 0, 256},
    };

    VkDescriptorUpdateTemplateEntry tmpl_entries[2]{};
    tmpl_entries[0] = {0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       offsetof(TemplateData, img), sizeof(VkDescriptorImageInfo)};
    tmpl_entries[1] = {5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                       offsetof(TemplateData, ubo), sizeof(VkDescriptorBufferInfo)};

    VkDescriptorUpdateTemplateCreateInfo utci{};


    utci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
    utci.descriptorUpdateEntryCount = 2;
    utci.pDescriptorUpdateEntries = tmpl_entries;
    utci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    utci.descriptorSetLayout = dsl;
    VkDescriptorUpdateTemplate upd_tmpl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorUpdateTemplate(dev, &utci, nullptr, &upd_tmpl));
    gdpa_upd_tmpl(dev, dset, upd_tmpl, &tmpl_data);

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkDescriptorSetLayout set_layouts[2] = {dsl, push_dsl != VK_NULL_HANDLE ? push_dsl : dsl};
    VkPipelineLayoutCreateInfo plci{};

    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = push_dsl != VK_NULL_HANDLE ? 2u : 1u;
    plci.pSetLayouts = set_layouts;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout));

    VkDescriptorUpdateTemplate push_tmpl = VK_NULL_HANDLE;
    if (push_dsl != VK_NULL_HANDLE) {
        VkDescriptorUpdateTemplateCreateInfo putci = utci;
        putci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
        putci.descriptorSetLayout = VK_NULL_HANDLE;
        putci.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        putci.pipelineLayout = pipe_layout;
        putci.set = 1;
        VK_CHECK(vkCreateDescriptorUpdateTemplate(dev, &putci, nullptr, &push_tmpl));
    }

    auto spv_sv = ReadSpv(argv[1]);
    auto spv_sf = ReadSpv(argv[2]);
    auto spv_uv = ReadSpv(argv[3]);
    auto spv_uf = ReadSpv(argv[4]);
    auto make_mod = [&](const std::vector<uint32_t>& code) {
        VkShaderModuleCreateInfo smci{};

        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule m = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &m));
        return m;
    };
    VkShaderModule mod_sv = make_mod(spv_sv);
    VkShaderModule mod_sf = make_mod(spv_sf);
    VkShaderModule mod_uv = make_mod(spv_uv);
    VkShaderModule mod_uf = make_mod(spv_uf);

    auto make_pipe = [&](VkShaderModule vs, VkShaderModule fs, VkFormat col_fmt, VkFormat dep_fmt,
                         bool depth_write) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                     VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                     VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
        VkPipelineVertexInputStateCreateInfo vi{};

        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};

        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};

        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};

        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};

        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};

        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = dep_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{};

        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};

        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dyns;
        VkPipelineRenderingCreateInfo prci{};

        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 1;
        prci.pColorAttachmentFormats = &col_fmt;
        prci.depthAttachmentFormat = dep_fmt;
        VkGraphicsPipelineCreateInfo gpci{};

        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn;
        gpci.layout = pipe_layout;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &p));
        return p;
    };

    VkPipeline pipe_scene_a =
        make_pipe(mod_sv, mod_sf, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, true);
    VkPipeline pipe_scene_b =
        make_pipe(mod_sv, mod_sf, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, true);
    VkPipeline pipe_ui =
        make_pipe(mod_uv, mod_uf, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_UNDEFINED, false);

    VkCommandPoolCreateInfo cpci{};


    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qf;
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBufferAllocateInfo cbai{};

    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkFenceCreateInfo fci{};


    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkSemaphoreCreateInfo semci{};

    semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore acq_sem = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &semci, nullptr, &acq_sem));

    auto run_full_frame = [&](int frame_idx) {
        uint32_t img_idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{};

        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        VkImageMemoryBarrier b_init[4]{};
        for (int i = 0; i < 4; ++i) {
            b_init[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_init[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b_init[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        b_init[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_init[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b_init[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b_init[0].image = scene_col;
        b_init[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b_init[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_init[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        b_init[1].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        b_init[1].image = scene_dep;
        b_init[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        b_init[2].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_init[2].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_init[2].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_init[2].image = tex_img;
        b_init[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b_init[3].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_init[3].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b_init[3].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b_init[3].image = sw_imgs[img_idx];
        b_init[3].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        gdpa_barrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0,
                     0, nullptr, 0, nullptr, 4, b_init);

        VkRenderingAttachmentInfo cai{};


        cai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        cai.imageView = scene_col_v;
        cai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        cai.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        cai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo dai{};

        dai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dai.imageView = scene_dep_v;
        dai.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dai.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dai.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{};

        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &cai;
        ri.pDepthAttachment = &dai;

        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0.0f, 0.0f, (float)kW, (float)kH, 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        gdpa_set_vp(cmd, 0, 1, &vp);
        gdpa_set_sc(cmd, 0, 1, &sc);
        gdpa_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_scene_a);
        gdpa_bind_dset(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset, 0, nullptr);
        float pc_vals[8] = {0.01f * (float)frame_idx, 1.0f, 0, 0, 0, 0, 0, 0};
        gdpa_push_const(cmd, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof(pc_vals), pc_vals);
        vkCmdBindIndexBuffer(cmd, idx_buf, 0, VK_INDEX_TYPE_UINT16);
        gdpa_draw_idx(cmd, 3, 1, 0, 0, 0);
        vkCmdEndRendering(cmd);

        VkImageMemoryBarrier b_scene{};


        b_scene.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_scene.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b_scene.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_scene.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b_scene.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_scene.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_scene.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_scene.image = scene_col;
        b_scene.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        gdpa_barrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_scene);

        VkRenderingAttachmentInfo sw_cai{};


        sw_cai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        sw_cai.imageView = sw_views[img_idx];
        sw_cai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        sw_cai.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sw_cai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo sw_ri{};

        sw_ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        sw_ri.renderArea = {{0, 0}, {kW, kH}};
        sw_ri.layerCount = 1;
        sw_ri.colorAttachmentCount = 1;
        sw_ri.pColorAttachments = &sw_cai;
        vkCmdBeginRendering(cmd, &sw_ri);
        gdpa_set_vp(cmd, 0, 1, &vp);
        gdpa_set_sc(cmd, 0, 1, &sc);
        gdpa_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_ui);
        gdpa_bind_dset(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        VkImageMemoryBarrier b_pres{};


        b_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b_pres.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b_pres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_pres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_pres.image = sw_imgs[img_idx];
        b_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        gdpa_barrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_pres);

        VK_CHECK(vkEndCommandBuffer(cmd));
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{};

        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &acq_sem;
        si.pWaitDstStageMask = &wait_stage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));

        VkPresentInfoKHR pi{};


        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &img_idx;
        VK_CHECK(vkQueuePresentKHR(queue, &pi));
    };

    using Clock = std::chrono::steady_clock;
    constexpr uint32_t kN = 100000;

    VkCommandBufferBeginInfo bi_pres{};
    bi_pres.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi_pres.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    // --- Benchmark 5: 500 vkQueuePresentKHR + XQueryKeymap spy ---
    const unsigned long xqk_before = total_xqk ? total_xqk() : 0;
    const unsigned long pres_xqk_before = present_xqk ? present_xqk() : 0;
    double present_total_us = 0.0;
    constexpr uint32_t kPresents = 500;
    for (uint32_t p = 0; p < kPresents; ++p) {
        uint32_t img_idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi_pres));
        VkImageMemoryBarrier b_pres{};
        b_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_pres.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b_pres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_pres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_pres.image = sw_imgs[img_idx];
        b_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        gdpa_barrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                     0, 0, nullptr, 0, nullptr, 1, &b_pres);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &acq_sem;
        si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));

        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &img_idx;
        if (enter_present) enter_present();
        const auto tp0 = Clock::now();
        VK_CHECK(vkQueuePresentKHR(queue, &pi));
        const auto tp1 = Clock::now();
        if (leave_present) leave_present();
        present_total_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();
    }
    const unsigned long xqk_after = total_xqk ? total_xqk() : 0;
    const unsigned long pres_xqk_after = present_xqk ? present_xqk() : 0;

    // Warmup 3 full 3D + DRS + Upscaler + UI frames
    for (int f = 0; f < 3; ++f) run_full_frame(f);

    // --- TLS pipeline & command-buffer cache invalidation stress test + Metaphor-scale frame ---
    {
        for (int round = 0; round < 4; ++round) {
            VkPipeline temp_pipes[8]{};
            for (int i = 0; i < 8; ++i) {
                temp_pipes[i] = make_pipe(mod_sv, mod_sf, VK_FORMAT_R16G16B16A16_SFLOAT,
                                          VK_FORMAT_D32_SFLOAT, (i & 1) == 0);
            }
            VkCommandBuffer temp_cmd = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo tcbai{};
            tcbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            tcbai.commandPool = pool;
            tcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            tcbai.commandBufferCount = 1;
            VK_CHECK(vkAllocateCommandBuffers(dev, &tcbai, &temp_cmd));
            VkCommandBufferBeginInfo tbi{};
            tbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            tbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(temp_cmd, &tbi));

            VkRenderingAttachmentInfo tcai{};
            tcai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            tcai.imageView = scene_col_v;
            tcai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            tcai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            tcai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo tdai{};
            tdai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            tdai.imageView = scene_dep_v;
            tdai.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            tdai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            tdai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo tri{};
            tri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            tri.renderArea = {{0, 0}, {kW, kH}};
            tri.layerCount = 1;
            tri.colorAttachmentCount = 1;
            tri.pColorAttachments = &tcai;
            tri.pDepthAttachment = &tdai;
            vkCmdBeginRendering(temp_cmd, &tri);
            VkViewport tvp{0.0f, 0.0f, (float)kW, (float)kH, 0.0f, 1.0f};
            VkRect2D tsc{{0, 0}, {kW, kH}};
            gdpa_set_vp(temp_cmd, 0, 1, &tvp);
            gdpa_set_sc(temp_cmd, 0, 1, &tsc);
            gdpa_bind_dset(temp_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset, 0,
                           nullptr);
            vkCmdBindIndexBuffer(temp_cmd, idx_buf, 0, VK_INDEX_TYPE_UINT16);
            for (int i = 0; i < 8; ++i) {
                gdpa_bind_pipe(temp_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, temp_pipes[i]);
                gdpa_draw_idx(temp_cmd, 3, 1, 0, 0, 0);
            }
            vkCmdEndRendering(temp_cmd);
            VK_CHECK(vkEndCommandBuffer(temp_cmd));
            VK_CHECK(vkResetCommandBuffer(temp_cmd, 0));
            vkFreeCommandBuffers(dev, pool, 1, &temp_cmd);
            for (int i = 0; i < 8; ++i) {
                vkDestroyPipeline(dev, temp_pipes[i], nullptr);
            }
        }
        VK_CHECK(vkResetCommandPool(dev, pool, 0));
        run_full_frame(3);

        VkPipeline meta_pipes[16]{};
        for (int i = 0; i < 16; ++i) {
            meta_pipes[i] = make_pipe(mod_sv, mod_sf, VK_FORMAT_R16G16B16A16_SFLOAT,
                                      VK_FORMAT_D32_SFLOAT, (i % 3) != 0);
        }
        VkCommandBuffer meta_cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo mcbai{};
        mcbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        mcbai.commandPool = pool;
        mcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        mcbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &mcbai, &meta_cmd));

        auto record_metaphor_frame = [&]() {
            VkCommandBufferBeginInfo mbi{};
            mbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            mbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkResetCommandBuffer(meta_cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(meta_cmd, &mbi));

            VkRenderingAttachmentInfo mcai{};
            mcai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            mcai.imageView = scene_col_v;
            mcai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            mcai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            mcai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo mdai{};
            mdai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            mdai.imageView = scene_dep_v;
            mdai.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            mdai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            mdai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo mri{};
            mri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            mri.renderArea = {{0, 0}, {kW, kH}};
            mri.layerCount = 1;
            mri.colorAttachmentCount = 1;
            mri.pColorAttachments = &mcai;
            mri.pDepthAttachment = &mdai;

            VkViewport mvp{0.0f, 0.0f, (float)kW, (float)kH, 0.0f, 1.0f};
            VkRect2D msc{{0, 0}, {kW, kH}};
            constexpr int kPasses = 30;
            constexpr int kBindsPerPass = 31;
            constexpr int kBinds = kPasses * kBindsPerPass;
            constexpr int kDraws = 5505;
            for (int p = 0; p < kPasses; ++p) {
                vkCmdBeginRendering(meta_cmd, &mri);
                gdpa_set_vp(meta_cmd, 0, 1, &mvp);
                gdpa_set_sc(meta_cmd, 0, 1, &msc);
                gdpa_bind_dset(meta_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset,
                               0, nullptr);
                vkCmdBindIndexBuffer(meta_cmd, idx_buf, 0, VK_INDEX_TYPE_UINT16);
                for (int b = 0; b < kBindsPerPass; ++b) {
                    gdpa_bind_pipe(meta_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                   meta_pipes[(p + b) & 15]);
                    const int bind_index = p * kBindsPerPass + b;
                    const int dcount = kDraws / kBinds + (bind_index < kDraws % kBinds);
                    for (int d = 0; d < dcount; ++d) {
                        gdpa_draw_idx(meta_cmd, 3, 1, 0, 0, 0);
                    }
                }
                vkCmdEndRendering(meta_cmd);
            }
            VK_CHECK(vkEndCommandBuffer(meta_cmd));
        };

        // Warmup Metaphor-scale recording (compiles variants once)
        for (int w = 0; w < 3; ++w) record_metaphor_frame();

        constexpr int kMetaFrames = 100;
        const auto tm0 = Clock::now();
        for (int f = 0; f < kMetaFrames; ++f) {
            record_metaphor_frame();
        }
        const auto tm1 = Clock::now();
        const double meta_frame_us =
            std::chrono::duration<double, std::micro>(tm1 - tm0).count() / kMetaFrames;
        std::printf("metaphor_frame_rec_us=%.2f (5505 draws, 930 binds, 30 passes)\n",
                    meta_frame_us);

        vkFreeCommandBuffers(dev, pool, 1, &meta_cmd);
        for (int i = 0; i < 16; ++i) {
            vkDestroyPipeline(dev, meta_pipes[i], nullptr);
        }
    }



    VkCommandBufferBeginInfo bi{};


    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkRenderingAttachmentInfo cai{};

    cai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    cai.imageView = scene_col_v;
    cai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    cai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    cai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo dai{};

    dai.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    dai.imageView = scene_dep_v;
    dai.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    dai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    dai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};

    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &cai;
    ri.pDepthAttachment = &dai;

    // --- Benchmark 1: 100k GDPA (vkCmdBindPipeline + vkCmdDrawIndexed) in active 3D DRS pass ---
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdBeginRendering(cmd, &ri);
    VkViewport vp{0.0f, 0.0f, (float)kW, (float)kH, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    gdpa_set_vp(cmd, 0, 1, &vp);
    gdpa_set_sc(cmd, 0, 1, &sc);
    gdpa_bind_dset(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset, 0, nullptr);
    vkCmdBindIndexBuffer(cmd, idx_buf, 0, VK_INDEX_TYPE_UINT16);

    const auto t1_start = Clock::now();
    for (uint32_t i = 0; i < kN; ++i) {
        gdpa_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, (i & 1u) ? pipe_scene_b : pipe_scene_a);
        gdpa_draw_idx(cmd, 0, 1, 0, 0, 0);
    }
    const auto t1_end = Clock::now();
    vkCmdEndRendering(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));
    const double bind_draw_us =
        std::chrono::duration<double, std::micro>(t1_end - t1_start).count();

    // --- Benchmark 2: 100k GDPA DXVK draw sequence ---
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindIndexBuffer(cmd, idx_buf, 0, VK_INDEX_TYPE_UINT16);
    float pc_vals[8] = {1.0f, 1.0f, 0, 0, 0, 0, 0, 0};

    const auto t2_start = Clock::now();
    for (uint32_t i = 0; i < kN; ++i) {
        gdpa_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, (i & 1u) ? pipe_scene_b : pipe_scene_a);
        if (push_tmpl != VK_NULL_HANDLE && gdpa_push_desc_tmpl != nullptr) {
            gdpa_push_desc_tmpl(cmd, push_tmpl, pipe_layout, 1, &tmpl_data);
        } else {
            gdpa_bind_dset(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset, 0,
                           nullptr);
        }
        gdpa_set_vp(cmd, 0, 1, &vp);
        gdpa_set_sc(cmd, 0, 1, &sc);
        gdpa_push_const(cmd, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, 32, pc_vals);
        gdpa_draw_idx(cmd, 0, 1, 0, 0, 0);
    }
    const auto t2_end = Clock::now();
    vkCmdEndRendering(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));
    const double dxvk_loop_us =
        std::chrono::duration<double, std::micro>(t2_end - t2_start).count();

    // --- Benchmark 2b: 4-thread concurrent CB recording (4 x 25k DXVK draw sequences) ---
    VkCommandPool mt_pools[4]{};
    VkCommandBuffer mt_cmds[4]{};
    for (int t = 0; t < 4; ++t) {
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &mt_pools[t]));
        VkCommandBufferAllocateInfo a{};

        a.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        a.commandPool = mt_pools[t];
        a.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        a.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &a, &mt_cmds[t]));
    }
    const auto t2b_start = Clock::now();
    {
        std::vector<std::thread> workers;
        workers.reserve(4);
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t]() {
                VkCommandBuffer c = mt_cmds[t];
                VK_CHECK(vkBeginCommandBuffer(c, &bi));
                vkCmdBeginRendering(c, &ri);
                vkCmdBindIndexBuffer(c, idx_buf, 0, VK_INDEX_TYPE_UINT16);
                for (uint32_t i = 0; i < kN / 4; ++i) {
                    gdpa_bind_pipe(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                   (i & 1u) ? pipe_scene_b : pipe_scene_a);
                    if (push_tmpl != VK_NULL_HANDLE && gdpa_push_desc_tmpl != nullptr) {
                        gdpa_push_desc_tmpl(c, push_tmpl, pipe_layout, 1, &tmpl_data);
                    } else {
                        gdpa_bind_dset(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset,
                                       0, nullptr);
                    }
                    gdpa_set_vp(c, 0, 1, &vp);
                    gdpa_set_sc(c, 0, 1, &sc);
                    gdpa_push_const(c, pipe_layout,
                                    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32,
                                    pc_vals);
                    gdpa_draw_idx(c, 0, 1, 0, 0, 0);
                }
                vkCmdEndRendering(c);
                VK_CHECK(vkEndCommandBuffer(c));
            });
        }
        for (auto& w : workers) w.join();
    }
    const auto t2b_end = Clock::now();
    const double mt4_dxvk_us =
        std::chrono::duration<double, std::micro>(t2b_end - t2b_start).count();
    for (int t = 0; t < 4; ++t) vkDestroyCommandPool(dev, mt_pools[t], nullptr);

    // --- Benchmark 3: 100k GDPA Descriptor Updates (50k Template + 50k vkUpdateDescriptorSets) ---
    VkDescriptorImageInfo dii{sampler, tex_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet writes[2]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 5, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
    const auto t3_start = Clock::now();
    for (uint32_t i = 0; i < kN / 2; ++i) {
        gdpa_upd_tmpl(dev, dset, upd_tmpl, &tmpl_data);
        gdpa_upd_sets(dev, 2, writes, 0, nullptr);
    }
    const auto t3_end = Clock::now();
    const double desc_upd_us =
        std::chrono::duration<double, std::micro>(t3_end - t3_start).count();

    // --- Benchmark 4: 50k GDPA vkCmdPipelineBarrier ---
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkImageMemoryBarrier imb{};

    imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    imb.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    imb.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    imb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.image = tex_img;
    imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const auto t4_start = Clock::now();
    for (uint32_t i = 0; i < 50000; ++i) {
        gdpa_barrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &imb);
    }
    const auto t4_end = Clock::now();
    VK_CHECK(vkEndCommandBuffer(cmd));
    const double barrier_us =
        std::chrono::duration<double, std::micro>(t4_end - t4_start).count();

    // --- Benchmark 0: 50 full frames (3D pass + pre-UI upscaler + UI pass + Submit + Present) ---
    const auto t0_start = Clock::now();
    for (int f = 0; f < 50; ++f) run_full_frame(10 + f);
    const auto t0_end = Clock::now();
    const double upscale_50_us =
        std::chrono::duration<double, std::micro>(t0_end - t0_start).count();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    std::printf("BENCH upscale_50_frames_us=%.1f (%.2f us/frame)\n", upscale_50_us,
                upscale_50_us / 50.0);
    std::printf("BENCH gdpa_bind_draw_100k_us=%.1f (%.1f ns/iter)\n", bind_draw_us,
                bind_draw_us * 1000.0 / kN);
    std::printf("BENCH gdpa_dxvk_loop_100k_us=%.1f (%.1f ns/iter)\n", dxvk_loop_us,
                dxvk_loop_us * 1000.0 / kN);
    std::printf("BENCH mt4_dxvk_loop_100k_us=%.1f (%.1f ns/iter wall)\n", mt4_dxvk_us,
                mt4_dxvk_us * 1000.0 / kN);
    std::printf("BENCH gdpa_desc_update_100k_us=%.1f (%.1f ns/iter)\n", desc_upd_us,
                desc_upd_us * 1000.0 / kN);
    std::printf("BENCH gdpa_barriers_50k_us=%.1f (%.1f ns/iter)\n", barrier_us,
                barrier_us * 1000.0 / 50000.0);
    std::printf("BENCH present_500_us=%.1f (%.2f us/present) present_xquerykeymap=%lu bg_xquerykeymap=%lu\n",
                present_total_us, present_total_us / kPresents,
                pres_xqk_after - pres_xqk_before, xqk_after - xqk_before);

    vkDeviceWaitIdle(dev);
    vkDestroySemaphore(dev, acq_sem, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyPipeline(dev, pipe_scene_a, nullptr);
    vkDestroyPipeline(dev, pipe_scene_b, nullptr);
    vkDestroyPipeline(dev, pipe_ui, nullptr);
    vkDestroyShaderModule(dev, mod_sv, nullptr);
    vkDestroyShaderModule(dev, mod_sf, nullptr);
    vkDestroyShaderModule(dev, mod_uv, nullptr);
    vkDestroyShaderModule(dev, mod_uf, nullptr);
    if (push_tmpl) vkDestroyDescriptorUpdateTemplate(dev, push_tmpl, nullptr);
    vkDestroyDescriptorUpdateTemplate(dev, upd_tmpl, nullptr);
    vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
    if (push_dsl) vkDestroyDescriptorSetLayout(dev, push_dsl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkUnmapMemory(dev, ubo_mem);
    vkUnmapMemory(dev, idx_mem);
    vkDestroyBuffer(dev, ubo_buf, nullptr);
    vkFreeMemory(dev, ubo_mem, nullptr);
    vkDestroyBuffer(dev, idx_buf, nullptr);
    vkFreeMemory(dev, idx_mem, nullptr);
    vkDestroySampler(dev, sampler, nullptr);
    vkDestroyImageView(dev, tex_v, nullptr);
    vkDestroyImage(dev, tex_img, nullptr);
    vkFreeMemory(dev, tex_m, nullptr);
    vkDestroyImageView(dev, scene_col_v, nullptr);
    vkDestroyImage(dev, scene_col, nullptr);
    vkFreeMemory(dev, scene_col_m, nullptr);
    vkDestroyImageView(dev, scene_dep_v, nullptr);
    vkDestroyImage(dev, scene_dep, nullptr);
    vkFreeMemory(dev, scene_dep_m, nullptr);
    for (auto v : sw_views) vkDestroyImageView(dev, v, nullptr);
    vkDestroySwapchainKHR(dev, swapchain, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    if (x_dpy) { XDestroyWindow(x_dpy, x_win); XCloseDisplay(x_dpy); }
    return 0;
}
