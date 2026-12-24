// SPDX-License-Identifier: GPL-2.0-only
#define _GNU_SOURCE
#include "gb_vk.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GPU_TIMEOUT_NS (10ull * 1000000000ull)

bool gb_vk_want_pipeline_stats = false;

/* ---------------- instance / device ---------------- */

static VkInstance
make_instance(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "gpubench",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst;
   VkResult r = vkCreateInstance(&ci, NULL, &inst);
   if (r != VK_SUCCESS)
      gb_die("vkCreateInstance failed: %d", (int)r);
   return inst;
}

static VkPhysicalDevice
pick_pdev(VkInstance inst, int index)
{
   uint32_t n = 0;
   vkEnumeratePhysicalDevices(inst, &n, NULL);
   if (!n)
      gb_die("no Vulkan devices");
   VkPhysicalDevice *p = calloc(n, sizeof(*p));
   vkEnumeratePhysicalDevices(inst, &n, p);
   if (index < 0 || (uint32_t)index >= n)
      gb_die("device index %d out of range (%u devices)", index, n);
   VkPhysicalDevice d = p[index];
   free(p);
   return d;
}

static uint32_t
pick_family(VkPhysicalDevice pd, uint32_t *count)
{
   uint32_t n = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, NULL);
   VkQueueFamilyProperties *q = calloc(n, sizeof(*q));
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, q);
   for (uint32_t i = 0; i < n; i++) {
      VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
      if ((q[i].queueFlags & need) == need) {
         *count = q[i].queueCount;
         free(q);
         return i;
      }
   }
   gb_die("no graphics+compute queue family");
}

int
gb_vk_probe_queue_count(int device_index)
{
   VkInstance inst = make_instance();
   uint32_t count = 0;
   pick_family(pick_pdev(inst, device_index), &count);
   vkDestroyInstance(inst, NULL);
   return (int)count;
}

int
gb_vk_create(struct gb_vk *vk, int device_index, int nqueues)
{
   memset(vk, 0, sizeof(*vk));
   vk->instance = make_instance();
   vk->pdev = pick_pdev(vk->instance, device_index);
   vk->qfam = pick_family(vk->pdev, &vk->family_queue_count);

   VkPhysicalDeviceDriverProperties drv = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
   VkPhysicalDeviceSubgroupProperties subp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      .pNext = &drv,
   };
#ifdef VK_EXT_descriptor_buffer
   VkPhysicalDeviceDescriptorBufferPropertiesEXT dbp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
      .pNext = &subp,
   };
#endif
   /* Probe device extensions before querying optional property structs. */
   uint32_t nexts = 0;
   vkEnumerateDeviceExtensionProperties(vk->pdev, NULL, &nexts, NULL);
   VkExtensionProperties *extp = nexts ? calloc(nexts, sizeof(*extp)) : NULL;
   if (nexts)
      vkEnumerateDeviceExtensionProperties(vk->pdev, NULL, &nexts, extp);
   bool ext_local_read = false, ext_pipe_stats = false, ext_desc_buf = false;
   for (uint32_t i = 0; i < nexts; i++) {
      if (!strcmp(extp[i].extensionName, VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME))
         ext_local_read = true;
      if (!strcmp(extp[i].extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME))
         ext_pipe_stats = true;
#ifdef VK_EXT_descriptor_buffer
      if (!strcmp(extp[i].extensionName, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME))
         ext_desc_buf = true;
#endif
   }
   free(extp);

   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
#ifdef VK_EXT_descriptor_buffer
      .pNext = ext_desc_buf ? (void *)&dbp : (void *)&subp,
#else
      .pNext = &subp,
#endif
   };
   vkGetPhysicalDeviceProperties2(vk->pdev, &p2);
   vk->props = p2.properties;
   snprintf(vk->driver_name, sizeof(vk->driver_name), "%s", drv.driverName);
   snprintf(vk->driver_info, sizeof(vk->driver_info), "%s", drv.driverInfo);
   vk->ts_period_ns = vk->props.limits.timestampPeriod;
   vk->subgroup_size = subp.subgroupSize;
   vk->has_subgroup_ballot = (subp.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0 &&
                             (subp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
   vk->has_subgroup_arithmetic = (subp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0 &&
                                 (subp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
#ifdef VK_EXT_descriptor_buffer
   if (ext_desc_buf) {
      vk->desc_buf_offset_align = dbp.descriptorBufferOffsetAlignment;
      vk->ubo_desc_size = dbp.uniformBufferDescriptorSize;
   }
#endif
   vkGetPhysicalDeviceMemoryProperties(vk->pdev, &vk->memprops);

   uint32_t nq;
   vkGetPhysicalDeviceQueueFamilyProperties(vk->pdev, &nq, NULL);
   VkQueueFamilyProperties *qp = calloc(nq, sizeof(*qp));
   vkGetPhysicalDeviceQueueFamilyProperties(vk->pdev, &nq, qp);
   uint32_t bits = qp[vk->qfam].timestampValidBits;
   vk->ts_mask = bits >= 64 ? ~0ull : bits ? ((1ull << bits) - 1) : 0;
   free(qp);

   if (nqueues > (int)vk->family_queue_count)
      return -1;
   if (nqueues > GB_MAX_QUEUES)
      nqueues = GB_MAX_QUEUES;
   vk->nqueues = nqueues;

   VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
   VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                           .pNext = &f13};
   VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                           .pNext = &f12};
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR flr = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
   };
#ifdef VK_EXT_descriptor_buffer
   VkPhysicalDeviceDescriptorBufferFeaturesEXT fdb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
   };
#endif
   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
   };
   VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
   void **ftail = &f13.pNext;
   if (ext_local_read) {
      *ftail = &flr;
      ftail = &flr.pNext;
   }
#ifdef VK_EXT_descriptor_buffer
   if (ext_desc_buf) {
      *ftail = &fdb;
      ftail = &fdb.pNext;
   }
#else
   (void)ext_desc_buf;
#endif
   if (gb_vk_want_pipeline_stats && ext_pipe_stats)
      *ftail = &pef;

   vkGetPhysicalDeviceFeatures2(vk->pdev, &f2);
   if (!f12.timelineSemaphore || !f12.hostQueryReset || !f13.synchronization2 || !f13.dynamicRendering)
      gb_die("device lacks timelineSemaphore/hostQueryReset/synchronization2/dynamicRendering");

   vk->has_local_read = ext_local_read && flr.dynamicRenderingLocalRead;
   vk->has_draw_indirect_count = f12.drawIndirectCount;
   vk->has_descriptor_indexing =
      f12.descriptorIndexing && f12.runtimeDescriptorArray && f12.shaderSampledImageArrayNonUniformIndexing;
   vk->has_uab_sampled_images =
      f12.descriptorIndexing && f12.descriptorBindingSampledImageUpdateAfterBind &&
      f12.descriptorBindingPartiallyBound && f2.features.shaderSampledImageArrayDynamicIndexing;
   vk->has_float16 = f12.shaderFloat16;
   vk->has_8bit_storage = f12.storageBuffer8BitAccess && f12.shaderInt8;
   vk->has_buffer_device_address = f12.bufferDeviceAddress;
#ifdef VK_EXT_descriptor_buffer
   vk->has_descriptor_buffer = ext_desc_buf && fdb.descriptorBuffer && vk->has_buffer_device_address;
#endif
   vk->max_sampled_images = vk->props.limits.maxPerStageDescriptorSampledImages;

   VkPhysicalDeviceVulkan13Features e13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                           .synchronization2 = VK_TRUE,
                                           .dynamicRendering = VK_TRUE};
   VkPhysicalDeviceVulkan12Features e12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &e13,
      .timelineSemaphore = VK_TRUE,
      .hostQueryReset = VK_TRUE,
      .drawIndirectCount = vk->has_draw_indirect_count ? VK_TRUE : VK_FALSE,
      .descriptorIndexing = (vk->has_descriptor_indexing || vk->has_uab_sampled_images) ? VK_TRUE : VK_FALSE,
      .descriptorBindingSampledImageUpdateAfterBind = vk->has_uab_sampled_images ? VK_TRUE : VK_FALSE,
      .descriptorBindingPartiallyBound = vk->has_uab_sampled_images ? VK_TRUE : VK_FALSE,
      .runtimeDescriptorArray = vk->has_descriptor_indexing ? VK_TRUE : VK_FALSE,
      .shaderSampledImageArrayNonUniformIndexing = vk->has_descriptor_indexing ? VK_TRUE : VK_FALSE,
      .shaderUniformBufferArrayNonUniformIndexing =
         (vk->has_descriptor_indexing && f12.shaderUniformBufferArrayNonUniformIndexing) ? VK_TRUE : VK_FALSE,
      .shaderFloat16 = vk->has_float16 ? VK_TRUE : VK_FALSE,
      .storageBuffer8BitAccess = vk->has_8bit_storage ? VK_TRUE : VK_FALSE,
      .shaderInt8 = vk->has_8bit_storage ? VK_TRUE : VK_FALSE,
      .bufferDeviceAddress = vk->has_buffer_device_address ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceVulkan11Features e11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &e12,
      .shaderDrawParameters = f11.shaderDrawParameters ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR elr = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
#ifdef VK_EXT_descriptor_buffer
   VkPhysicalDeviceDescriptorBufferFeaturesEXT edb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
   };
#endif
   VkPhysicalDeviceFeatures2 e2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &e11};
   if (f2.features.multiDrawIndirect)
      e2.features.multiDrawIndirect = VK_TRUE;
   if (f2.features.sampleRateShading)
      e2.features.sampleRateShading = VK_TRUE;
   if (f2.features.shaderUniformBufferArrayDynamicIndexing)
      e2.features.shaderUniformBufferArrayDynamicIndexing = VK_TRUE;
   if (f2.features.shaderSampledImageArrayDynamicIndexing)
      e2.features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
   const char *exts[8];
   uint32_t enabled_exts = 0;
   void **tail = &e13.pNext;
   vk->exec_props_enabled = pef.pipelineExecutableInfo;
   if (vk->exec_props_enabled) {
      *tail = &pef;
      tail = &pef.pNext;
      exts[enabled_exts++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
   }
   if (vk->has_local_read) {
      *tail = &elr;
      tail = &elr.pNext;
      exts[enabled_exts++] = VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME;
   }
#ifdef VK_EXT_descriptor_buffer
   if (vk->has_descriptor_buffer) {
      *tail = &edb;
      tail = &edb.pNext;
      exts[enabled_exts++] = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
   }
#endif

   float prio[GB_MAX_QUEUES];
   for (int i = 0; i < GB_MAX_QUEUES; i++)
      prio[i] = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = vk->qfam,
      .queueCount = (uint32_t)nqueues,
      .pQueuePriorities = prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &e2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = enabled_exts,
      .ppEnabledExtensionNames = exts,
   };
   GB_VK_CHECK(vkCreateDevice(vk->pdev, &dci, NULL, &vk->dev));
   for (int i = 0; i < nqueues; i++)
      vkGetDeviceQueue(vk->dev, vk->qfam, i, &vk->queues[i]);
   if (vk->has_local_read) {
      vk->cmd_set_attachment_locations =
         (PFN_vkCmdSetRenderingAttachmentLocationsKHR)vkGetDeviceProcAddr(vk->dev, "vkCmdSetRenderingAttachmentLocationsKHR");
      if (!vk->cmd_set_attachment_locations)
         vk->cmd_set_attachment_locations =
            (PFN_vkCmdSetRenderingAttachmentLocationsKHR)vkGetDeviceProcAddr(vk->dev, "vkCmdSetRenderingAttachmentLocations");
      vk->cmd_set_input_attachment_indices =
         (PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)vkGetDeviceProcAddr(vk->dev, "vkCmdSetRenderingInputAttachmentIndicesKHR");
      if (!vk->cmd_set_input_attachment_indices)
         vk->cmd_set_input_attachment_indices =
            (PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)vkGetDeviceProcAddr(vk->dev, "vkCmdSetRenderingInputAttachmentIndices");
      if (!vk->cmd_set_attachment_locations || !vk->cmd_set_input_attachment_indices)
         vk->has_local_read = false;
   }
#ifdef VK_EXT_descriptor_buffer
   if (vk->has_descriptor_buffer) {
      vk->get_dsl_size =
         (PFN_vkGetDescriptorSetLayoutSizeEXT)vkGetDeviceProcAddr(vk->dev, "vkGetDescriptorSetLayoutSizeEXT");
      vk->get_dsl_binding_offset =
         (PFN_vkGetDescriptorSetLayoutBindingOffsetEXT)vkGetDeviceProcAddr(vk->dev, "vkGetDescriptorSetLayoutBindingOffsetEXT");
      vk->get_descriptor =
         (PFN_vkGetDescriptorEXT)vkGetDeviceProcAddr(vk->dev, "vkGetDescriptorEXT");
      vk->cmd_bind_desc_bufs =
         (PFN_vkCmdBindDescriptorBuffersEXT)vkGetDeviceProcAddr(vk->dev, "vkCmdBindDescriptorBuffersEXT");
      vk->cmd_set_desc_buf_offsets =
         (PFN_vkCmdSetDescriptorBufferOffsetsEXT)vkGetDeviceProcAddr(vk->dev, "vkCmdSetDescriptorBufferOffsetsEXT");
      if (!vk->get_dsl_size || !vk->get_dsl_binding_offset || !vk->get_descriptor ||
          !vk->cmd_bind_desc_bufs || !vk->cmd_set_desc_buf_offsets || !vk->ubo_desc_size)
         vk->has_descriptor_buffer = false;
   }
#endif

   /* memory types */
   vk->mem_host = vk->mem_dev = UINT32_MAX;
   const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < vk->memprops.memoryTypeCount; i++) {
      VkMemoryPropertyFlags f = vk->memprops.memoryTypes[i].propertyFlags;
      if ((f & hv) == hv && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && vk->mem_host == UINT32_MAX)
         vk->mem_host = i;
      if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && vk->mem_dev == UINT32_MAX)
         vk->mem_dev = i;
   }
   if (vk->mem_host == UINT32_MAX)
      for (uint32_t i = 0; i < vk->memprops.memoryTypeCount; i++)
         if ((vk->memprops.memoryTypes[i].propertyFlags & hv) == hv) {
            vk->mem_host = i;
            break;
         }
   if (vk->mem_dev == UINT32_MAX)
      vk->mem_dev = vk->mem_host;

   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = vk->qfam,
   };
   GB_VK_CHECK(vkCreateCommandPool(vk->dev, &pci, NULL, &vk->oneshot_pool));
   return 0;
}

void
gb_vk_destroy(struct gb_vk *vk)
{
   if (vk->dev) {
      vkDeviceWaitIdle(vk->dev);
      vkDestroyCommandPool(vk->dev, vk->oneshot_pool, NULL);
      vkDestroyDevice(vk->dev, NULL);
   }
   if (vk->instance)
      vkDestroyInstance(vk->instance, NULL);
   memset(vk, 0, sizeof(*vk));
}

int
gb_vk_print_info(int device_index)
{
   struct gb_vk vk;
   gb_vk_create(&vk, device_index, 1);
   struct gb_json j;
   gb_json_init(&j);
   gb_json_obj_begin(&j, NULL);
   gb_json_str(&j, "schema", "gpubench-info/1");
   gb_json_str(&j, "api", "vulkan");
   gb_json_str(&j, "device_name", vk.props.deviceName);
   gb_json_str(&j, "driver_name", vk.driver_name);
   gb_json_str(&j, "driver_info", vk.driver_info);
   char b[64];
   snprintf(b, sizeof(b), "%u.%u.%u", VK_API_VERSION_MAJOR(vk.props.apiVersion),
            VK_API_VERSION_MINOR(vk.props.apiVersion), VK_API_VERSION_PATCH(vk.props.apiVersion));
   gb_json_str(&j, "api_version", b);
   snprintf(b, sizeof(b), "0x%x", vk.props.driverVersion);
   gb_json_str(&j, "driver_version", b);
   snprintf(b, sizeof(b), "0x%x", vk.props.vendorID);
   gb_json_str(&j, "vendor_id", b);
   snprintf(b, sizeof(b), "0x%x", vk.props.deviceID);
   gb_json_str(&j, "device_id", b);
   gb_json_num(&j, "timestamp_period_ns", vk.ts_period_ns);
   gb_json_int(&j, "queue_count", vk.family_queue_count);
   VkDeviceSize heap = 0;
   for (uint32_t i = 0; i < vk.memprops.memoryHeapCount; i++)
      if (vk.memprops.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
         heap += vk.memprops.memoryHeaps[i].size;
   gb_json_int(&j, "device_local_heap_bytes", (int64_t)heap);
   gb_json_obj_end(&j);
   puts(j.buf);
   gb_json_free(&j);
   gb_vk_destroy(&vk);
   return 0;
}

/* ---------------- resources ---------------- */

static uint32_t
mem_type_for(struct gb_vk *vk, uint32_t bits, uint32_t preferred)
{
   if (bits & (1u << preferred))
      return preferred;
   for (uint32_t i = 0; i < vk->memprops.memoryTypeCount; i++)
      if (bits & (1u << i))
         return i;
   gb_die("no memory type for bits 0x%x", bits);
}

void
gb_buf_create(struct gb_vk *vk, VkDeviceSize size, VkBufferUsageFlags usage, bool host, struct gb_buf *b)
{
   memset(b, 0, sizeof(*b));
   b->size = size;
   VkBufferCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   GB_VK_CHECK(vkCreateBuffer(vk->dev, &ci, NULL, &b->buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(vk->dev, b->buf, &req);
   VkMemoryAllocateFlagsInfo afi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   bool need_addr = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0;
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = need_addr ? &afi : NULL,
      .allocationSize = req.size,
      .memoryTypeIndex = mem_type_for(vk, req.memoryTypeBits, host ? vk->mem_host : vk->mem_dev),
   };
   GB_VK_CHECK(vkAllocateMemory(vk->dev, &ai, NULL, &b->mem));
   GB_VK_CHECK(vkBindBufferMemory(vk->dev, b->buf, b->mem, 0));
   if (host)
      GB_VK_CHECK(vkMapMemory(vk->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map));
   if (need_addr) {
      VkBufferDeviceAddressInfo bda = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = b->buf,
      };
      b->addr = vkGetBufferDeviceAddress(vk->dev, &bda);
   }
}

void
gb_buf_create_addr(struct gb_vk *vk, VkDeviceSize size, VkBufferUsageFlags usage, bool host, struct gb_buf *b)
{
   gb_buf_create(vk, size, usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, host, b);
}

void
gb_buf_destroy(struct gb_vk *vk, struct gb_buf *b)
{
   if (b->map)
      vkUnmapMemory(vk->dev, b->mem);
   vkDestroyBuffer(vk->dev, b->buf, NULL);
   vkFreeMemory(vk->dev, b->mem, NULL);
   memset(b, 0, sizeof(*b));
}

void
gb_img_create_ex(struct gb_vk *vk, uint32_t w, uint32_t h, VkFormat fmt, VkSampleCountFlagBits samples,
                 VkImageUsageFlags usage, VkImageAspectFlags aspect, struct gb_img *im)
{
   memset(im, 0, sizeof(*im));
   im->w = w;
   im->h = h;
   im->fmt = fmt;
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   GB_VK_CHECK(vkCreateImage(vk->dev, &ci, NULL, &im->img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(vk->dev, im->img, &req);
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = mem_type_for(vk, req.memoryTypeBits, vk->mem_dev),
   };
   GB_VK_CHECK(vkAllocateMemory(vk->dev, &ai, NULL, &im->mem));
   GB_VK_CHECK(vkBindImageMemory(vk->dev, im->img, im->mem, 0));
   if (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) {
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = im->img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmt,
         .subresourceRange = {aspect, 0, 1, 0, 1},
      };
      GB_VK_CHECK(vkCreateImageView(vk->dev, &vi, NULL, &im->view));
   }
}

void
gb_img_create(struct gb_vk *vk, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, struct gb_img *im)
{
   gb_img_create_ex(vk, w, h, fmt, VK_SAMPLE_COUNT_1_BIT, usage, VK_IMAGE_ASPECT_COLOR_BIT, im);
}

void
gb_buf_readback(struct gb_vk *vk, const struct gb_buf *src, void *dst, size_t bytes)
{
   struct gb_buf stg;
   gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &stg);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   VkDependencyInfo dependency = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                  .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
   vkCmdPipelineBarrier2(cb, &dependency);
   VkBufferCopy r = {0, 0, bytes};
   vkCmdCopyBuffer(cb, src->buf, stg.buf, 1, &r);
   barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   vkCmdPipelineBarrier2(cb, &dependency);
   gb_oneshot_end(vk, cb);
   memcpy(dst, stg.map, bytes);
   gb_buf_destroy(vk, &stg);
}

void
gb_buf_upload(struct gb_vk *vk, const void *src, struct gb_buf *dst, size_t bytes)
{
   struct gb_buf stg;
   gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &stg);
   memcpy(stg.map, src, bytes);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   VkBufferCopy r = {0, 0, bytes};
   vkCmdCopyBuffer(cb, stg.buf, dst->buf, 1, &r);
   gb_oneshot_end(vk, cb);
   gb_buf_destroy(vk, &stg);
}

void
gb_copy_to_host_barrier(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize bytes)
{
   VkBufferMemoryBarrier2 host_read = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .size = bytes,
   };
   VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &host_read,
   };
   vkCmdPipelineBarrier2(cb, &host_dep);
}

void
gb_img_readback(struct gb_vk *vk, const struct gb_img *im, VkImageLayout cur_layout, void *dst, size_t bpp)
{
   size_t bytes = (size_t)im->w * im->h * bpp;
   struct gb_buf stg;
   gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &stg);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   gb_img_barrier(cb, im->img, cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
   VkBufferImageCopy r = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {im->w, im->h, 1},
   };
   vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1, &r);
   gb_copy_to_host_barrier(cb, stg.buf, bytes);
   gb_img_barrier(cb, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_layout,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   gb_oneshot_end(vk, cb);
   memcpy(dst, stg.map, bytes);
   gb_buf_destroy(vk, &stg);
}

void
gb_img_destroy(struct gb_vk *vk, struct gb_img *im)
{
   if (im->view)
      vkDestroyImageView(vk->dev, im->view, NULL);
   vkDestroyImage(vk->dev, im->img, NULL);
   vkFreeMemory(vk->dev, im->mem, NULL);
   memset(im, 0, sizeof(*im));
}

void
gb_img_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
               VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
               VkAccessFlags2 dst_access)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = from,
      .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   vkCmdPipelineBarrier2(cb, &di);
}

VkCommandBuffer
gb_oneshot_begin(struct gb_vk *vk)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = vk->oneshot_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   GB_VK_CHECK(vkAllocateCommandBuffers(vk->dev, &ai, &cb));
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   GB_VK_CHECK(vkBeginCommandBuffer(cb, &bi));
   return cb;
}

void
gb_oneshot_end(struct gb_vk *vk, VkCommandBuffer cb)
{
   GB_VK_CHECK(vkEndCommandBuffer(cb));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   GB_VK_CHECK(vkQueueSubmit(vk->queues[0], 1, &si, VK_NULL_HANDLE));
   GB_VK_CHECK(vkQueueWaitIdle(vk->queues[0]));
   vkFreeCommandBuffers(vk->dev, vk->oneshot_pool, 1, &cb);
}

/* ---------------- pipelines ---------------- */

VkShaderModule
gb_shader(struct gb_vk *vk, const uint32_t *code, size_t bytes)
{
   VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = code,
   };
   VkShaderModule m;
   GB_VK_CHECK(vkCreateShaderModule(vk->dev, &ci, NULL, &m));
   return m;
}

static void
make_layout(struct gb_vk *vk, int nbuf, VkShaderStageFlags push_stages, uint32_t push_size, VkDescriptorType desc, struct gb_pipe *p)
{
   VkDescriptorSetLayoutBinding binds[8];
   for (int i = 0; i < nbuf; i++)
      binds[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = desc,
         .descriptorCount = 1,
         .stageFlags = desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_FRAGMENT_BIT,
      };
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = nbuf,
      .pBindings = binds,
   };
   if (nbuf) {
      GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &p->dsl));
      VkDescriptorPoolSize ps = {desc, nbuf};
      VkDescriptorPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes = &ps,
      };
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &pci, NULL, &p->dpool));
      VkDescriptorSetAllocateInfo sai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = p->dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &p->dsl,
      };
      GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &sai, &p->set));
   }
   VkPushConstantRange pr = {push_stages, 0, push_size};
   VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = nbuf ? 1 : 0,
      .pSetLayouts = &p->dsl,
      .pushConstantRangeCount = push_size ? 1 : 0,
      .pPushConstantRanges = &pr,
   };
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &p->layout));
   p->push_stages = push_stages;
   p->push_size = push_size;
}

void
gb_compute_pipe(struct gb_vk *vk, const uint32_t *code, size_t bytes, int nbuf, uint32_t push_size,
                struct gb_pipe *p)
{
   memset(p, 0, sizeof(*p));
   make_layout(vk, nbuf, VK_SHADER_STAGE_COMPUTE_BIT, push_size, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p);
   VkShaderModule m = gb_shader(vk, code, bytes);
   VkComputePipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = vk->exec_props_enabled ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = m,
         .pName = "main",
      },
      .layout = p->layout,
   };
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &ci, NULL, &p->pipe));
   vkDestroyShaderModule(vk->dev, m, NULL);
}

void
gb_pipe_set_buffers(struct gb_vk *vk, struct gb_pipe *p, struct gb_buf *const *bufs, int n)
{
   VkDescriptorBufferInfo bi[8];
   VkWriteDescriptorSet w[8];
   for (int i = 0; i < n; i++) {
      bi[i] = (VkDescriptorBufferInfo){bufs[i]->buf, 0, VK_WHOLE_SIZE};
      w[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = p->set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &bi[i],
      };
   }
   vkUpdateDescriptorSets(vk->dev, n, w, 0, NULL);
}

static void
graphics_pipe(struct gb_vk *vk, const uint32_t *vs, size_t vs_bytes, const uint32_t *fs, size_t fs_bytes,
                 VkFormat fmt, enum gb_blend blend, uint32_t push_size, int ndesc, VkDescriptorType desc, struct gb_pipe *p)
{
   memset(p, 0, sizeof(*p));
   make_layout(vk, ndesc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, push_size, desc, p);
   VkShaderModule mv = gb_shader(vk, vs, vs_bytes), mf = gb_shader(vk, fs, fs_bytes);
   VkPipelineShaderStageCreateInfo st[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = mv,
       .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = mf,
       .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState ba = {
      .colorWriteMask = 0xf,
   };
   if (blend == GB_BLEND_ALPHA) {
      ba.blendEnable = VK_TRUE;
      ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
      ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      ba.colorBlendOp = VK_BLEND_OP_ADD;
      ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      ba.alphaBlendOp = VK_BLEND_OP_ADD;
   }
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &ba,
   };
   VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn,
   };
   VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   VkGraphicsPipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &ri,
      .flags = vk->exec_props_enabled ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0,
      .stageCount = 2,
      .pStages = st,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &ds,
      .layout = p->layout,
   };
   GB_VK_CHECK(vkCreateGraphicsPipelines(vk->dev, VK_NULL_HANDLE, 1, &ci, NULL, &p->pipe));
   vkDestroyShaderModule(vk->dev, mv, NULL);
   vkDestroyShaderModule(vk->dev, mf, NULL);
}

void
gb_graphics_pipe(struct gb_vk *vk, const uint32_t *vs, size_t vs_bytes, const uint32_t *fs, size_t fs_bytes,
                 VkFormat fmt, enum gb_blend blend, uint32_t push_size, struct gb_pipe *p)
{
   graphics_pipe(vk, vs, vs_bytes, fs, fs_bytes, fmt, blend, push_size, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, p);
}

void
gb_texture_pipe(struct gb_vk *vk, const uint32_t *vs, size_t vs_bytes, const uint32_t *fs, size_t fs_bytes,
                VkFormat fmt, struct gb_pipe *p)
{
   graphics_pipe(vk, vs, vs_bytes, fs, fs_bytes, fmt, GB_BLEND_ALPHA, 16, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, p);
}

void
gb_uniform_pipe(struct gb_vk *vk, const uint32_t *vs, size_t vs_bytes, const uint32_t *fs, size_t fs_bytes,
                VkFormat fmt, uint32_t push_size, struct gb_pipe *p)
{
   graphics_pipe(vk, vs, vs_bytes, fs, fs_bytes, fmt, GB_BLEND_NONE, push_size, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, p);
}

void
gb_pipe_destroy(struct gb_vk *vk, struct gb_pipe *p)
{
   if (p->pipe)
      vkDestroyPipeline(vk->dev, p->pipe, NULL);
   if (p->layout)
      vkDestroyPipelineLayout(vk->dev, p->layout, NULL);
   if (p->dpool)
      vkDestroyDescriptorPool(vk->dev, p->dpool, NULL);
   if (p->dsl)
      vkDestroyDescriptorSetLayout(vk->dev, p->dsl, NULL);
   memset(p, 0, sizeof(*p));
}

void
gb_begin_render(VkCommandBuffer cb, const struct gb_img *im, const float clear[4])
{
   gb_begin_render_op(cb, im, clear, VK_ATTACHMENT_LOAD_OP_CLEAR);
}

void
gb_begin_render_op(VkCommandBuffer cb, const struct gb_img *im, const float clear[4],
                   VkAttachmentLoadOp load_op)
{
   VkRenderingAttachmentInfo ca = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = im->view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {clear[0], clear[1], clear[2], clear[3]},
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {im->w, im->h}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ca,
   };
   vkCmdBeginRendering(cb, &ri);
   VkViewport v = {0, 0, (float)im->w, (float)im->h, 0, 1};
   VkRect2D s = {{0, 0}, {im->w, im->h}};
   vkCmdSetViewport(cb, 0, 1, &v);
   vkCmdSetScissor(cb, 0, 1, &s);
}

/* ---------------- streams ---------------- */

void
gb_stream_init(struct gb_stream *s, struct gb_vk *vk, int queue_index, int depth, gb_record_fn record,
               gb_done_fn done, void *user)
{
   memset(s, 0, sizeof(*s));
   s->vk = vk;
   s->queue = vk->queues[queue_index];
   s->depth = depth;
   s->record = record;
   s->done = done;
   s->user = user;
   s->pools = calloc(depth, sizeof(VkCommandPool));
   s->cbs = calloc(depth, sizeof(VkCommandBuffer));
   s->submit_ns = calloc(depth, sizeof(uint64_t));
   for (int i = 0; i < depth; i++) {
      VkCommandPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = vk->qfam,
      };
      GB_VK_CHECK(vkCreateCommandPool(vk->dev, &pci, NULL, &s->pools[i]));
      VkCommandBufferAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = s->pools[i],
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      GB_VK_CHECK(vkAllocateCommandBuffers(vk->dev, &ai, &s->cbs[i]));
   }
   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tci};
   GB_VK_CHECK(vkCreateSemaphore(vk->dev, &sci, NULL, &s->tl));
   if (vk->ts_mask) {
      VkQueryPoolCreateInfo qci = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_TIMESTAMP,
         .queryCount = 2 * depth,
      };
      GB_VK_CHECK(vkCreateQueryPool(vk->dev, &qci, NULL, &s->qp));
      vkResetQueryPool(vk->dev, s->qp, 0, 2 * depth);
   }
}

void
gb_stream_set_parts(struct gb_stream *s, int parts, gb_record_part_fn record_part)
{
   if (parts <= 1 || !record_part)
      return;
   /* One pool per slot still: a slot's command buffers are reset together. */
   VkCommandBuffer *cbs = calloc((size_t)s->depth * (parts + 2), sizeof(VkCommandBuffer));
   for (int i = 0; i < s->depth; i++) {
      vkFreeCommandBuffers(s->vk->dev, s->pools[i], 1, &s->cbs[i]);
      VkCommandBufferAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = s->pools[i],
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = (uint32_t)parts + 2,
      };
      GB_VK_CHECK(vkAllocateCommandBuffers(s->vk->dev, &ai, &cbs[(size_t)i * (parts + 2)]));
   }
   free(s->cbs);
   s->cbs = cbs;
   s->parts = parts;
   s->record_part = record_part;
}

void
gb_stream_finish(struct gb_stream *s)
{
   VkSemaphoreWaitInfo wi = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1,
      .pSemaphores = &s->tl,
      .pValues = &s->value,
   };
   vkWaitSemaphores(s->vk->dev, &wi, GPU_TIMEOUT_NS);
   for (int i = 0; i < s->depth; i++)
      vkDestroyCommandPool(s->vk->dev, s->pools[i], NULL);
   vkDestroySemaphore(s->vk->dev, s->tl, NULL);
   if (s->qp)
      vkDestroyQueryPool(s->vk->dev, s->qp, NULL);
   free(s->pools);
   free(s->cbs);
   free(s->submit_ns);
   memset(s, 0, sizeof(*s));
}

static void
record_slot(struct gb_stream *s, int slot, uint64_t k, bool timed)
{
   vkResetCommandPool(s->vk->dev, s->pools[slot], 0);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (s->parts > 1) {
      /* The stamps go in command buffers of their own, so every part is
       * only what the test records. */
      VkCommandBuffer *cbs = &s->cbs[(size_t)slot * (s->parts + 2)];
      for (int p = 0; p < s->parts; p++) {
         vkBeginCommandBuffer(cbs[1 + p], &bi);
         s->record_part(s->user, cbs[1 + p], k, p);
         vkEndCommandBuffer(cbs[1 + p]);
      }
      if (timed) {
         vkBeginCommandBuffer(cbs[0], &bi);
         vkCmdWriteTimestamp2(cbs[0], VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, s->qp, 2 * slot);
         vkEndCommandBuffer(cbs[0]);
         vkBeginCommandBuffer(cbs[s->parts + 1], &bi);
         vkCmdWriteTimestamp2(cbs[s->parts + 1], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s->qp, 2 * slot + 1);
         vkEndCommandBuffer(cbs[s->parts + 1]);
      }
      return;
   }
   VkCommandBuffer cb = s->cbs[slot];
   vkBeginCommandBuffer(cb, &bi);
   if (timed)
      vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, s->qp, 2 * slot);
   if (s->record_output)
      s->record_output(s->user, cb, s->first_output + slot);
   else
      s->record(s->user, cb, k);
   if (timed)
      vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s->qp, 2 * slot + 1);
   vkEndCommandBuffer(cb);
}

static VkResult
submit_slot(struct gb_stream *s, int slot, uint64_t value, bool timed)
{
   VkCommandBufferSubmitInfo cbis[GB_MAX_PARTS + 2];
   uint32_t ncb = 1;
   if (s->parts > 1) {
      const VkCommandBuffer *cbs = &s->cbs[(size_t)slot * (s->parts + 2)];
      const int first = timed ? 0 : 1;
      ncb = (uint32_t)s->parts + (timed ? 2 : 0);
      for (uint32_t i = 0; i < ncb; i++)
         cbis[i] = (VkCommandBufferSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cbs[first + i],
         };
   } else {
      cbis[0] = (VkCommandBufferSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
         .commandBuffer = s->cbs[slot],
      };
   }
   VkSemaphoreSubmitInfo sig = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = s->tl,
      .value = value,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = ncb,
      .pCommandBufferInfos = cbis,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig,
   };
   return vkQueueSubmit2(s->queue, 1, &si, VK_NULL_HANDLE);
}

static int
wait_value(struct gb_stream *s, uint64_t value)
{
   VkSemaphoreWaitInfo wi = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1,
      .pSemaphores = &s->tl,
      .pValues = &value,
   };
   VkResult r = vkWaitSemaphores(s->vk->dev, &wi, GPU_TIMEOUT_NS);
   if (r != VK_SUCCESS) {
      gb_log("timeline wait for %llu failed: %d", (unsigned long long)value, (int)r);
      s->failed = true;
      return -1;
   }
   return 0;
}

double
gb_stream_once(struct gb_stream *s)
{
   uint64_t v = s->value + 1;
   record_slot(s, 0, v, false);
   uint64_t t0 = gb_now_ns();
   if (submit_slot(s, 0, v, false) != VK_SUCCESS)
      return -1;
   if (wait_value(s, v))
      return -1;
   uint64_t t1 = gb_now_ns();
   s->value = v;
   if (s->done)
      s->done(s->user, v, 0);
   return (t1 - t0) / 1e3;
}

int
gb_stream_run(struct gb_stream *s, bool timed, uint64_t t0, uint64_t warmup_ns, int nwin, uint64_t win_ns,
              struct gb_pass *out)
{
   memset(out, 0, sizeof(*out));
   out->nwin = nwin;
   out->win_s = win_ns / 1e9;
   out->timed = timed = timed && s->qp;
   const uint64_t tm0 = t0 + warmup_ns, t_end = tm0 + (uint64_t)nwin * win_ns;
   const uint64_t base = s->value;
   const int depth = s->depth;
   uint64_t k = 0, done = 0, last_end = 0;
   bool have_last = false;

   gb_sleep_until_ns(t0);
   for (;;) {
      uint64_t now = gb_now_ns();
      bool full = k - done >= (uint64_t)depth;
      if (!full && now >= t_end)
         break;
      if (full || (done < k && now >= t_end)) {
         /* complete the oldest submission */
         int slot = done % depth;
         if (wait_value(s, base + done + 1))
            break;
         uint64_t t = gb_now_ns();
         bool measured = t >= tm0 && t < t_end;
         if (measured) {
            out->win_count[(t - tm0) / win_ns]++;
            gb_samples_push(&out->latency, (t - s->submit_ns[slot]) / 1e3);
         }
         if (timed) {
            uint64_t ts[2];
            if (vkGetQueryPoolResults(s->vk->dev, s->qp, 2 * slot, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
               uint64_t a = ts[0] & s->vk->ts_mask, b = ts[1] & s->vk->ts_mask;
               if (measured) {
                  /* A driver may write the top-of-pipe stamp as soon as the
                   * queue reaches it, before earlier submissions finish, so
                   * b - a would include their work at depth > 1. Count this
                   * submission from the later of its stamp and the previous
                   * end. gpu_gap_us keeps the raw difference. */
                  uint64_t start = have_last && last_end > a ? last_end : a;
                  gb_samples_push(&out->gpu, b > start ? (double)(b - start) * s->vk->ts_period_ns / 1e3 : 0);
                  if (have_last)
                     gb_samples_push(&out->gap, ((double)a - (double)last_end) * s->vk->ts_period_ns / 1e3);
               }
               last_end = b;
               have_last = true;
            }
            vkResetQueryPool(s->vk->dev, s->qp, 2 * slot, 2);
         }
         if (s->done)
            s->done(s->user, base + done + 1, slot);
         done++;
         continue;
      }
      int slot = k % depth;
      uint64_t r0 = gb_now_ns();
      record_slot(s, slot, base + k + 1, timed);
      uint64_t r1 = gb_now_ns();
      s->submit_ns[slot] = r1;
      VkResult vr = submit_slot(s, slot, base + k + 1, timed);
      uint64_t r2 = gb_now_ns();
      if (vr != VK_SUCCESS) {
         gb_log("vkQueueSubmit2 failed: %d", (int)vr);
         s->failed = true;
         break;
      }
      if (r0 >= tm0 && r0 < t_end) {
         gb_samples_push(&out->record_cpu, (r1 - r0) / 1e3);
         gb_samples_push(&out->submit_cpu, (r2 - r1) / 1e3);
      }
      k++;
   }
   /* drain whatever is still in flight (not counted) */
   if (!s->failed && k > done)
      wait_value(s, base + k);
   if (timed && k > done)
      vkResetQueryPool(s->vk->dev, s->qp, 0, 2 * depth);
   if (s->done)
      for (; done < k; done++)
         s->done(s->user, base + done + 1, done % depth);
   s->value = base + k;
   for (int i = 0; i < nwin; i++)
      out->submits += out->win_count[i];
   out->failed = s->failed;
   return s->failed ? -1 : 0;
}

/* ---------------- stream test driver ---------------- */

struct thr {
   struct gb_stream *s;
   bool timed;
   uint64_t t0, warm, win;
   int nwin;
   struct gb_pass pass;
   pthread_t th;
};

static void *
thr_main(void *p)
{
   struct thr *t = p;
   gb_stream_run(t->s, t->timed, t->t0, t->warm, t->nwin, t->win, &t->pass);
   return NULL;
}

static void
run_threads(struct gb_stream *streams, int n, bool timed, uint64_t t0, uint64_t warm, int nwin, uint64_t win,
            struct gb_pass *out)
{
   struct thr *t = calloc(n, sizeof(*t));
   for (int i = 0; i < n; i++) {
      t[i] = (struct thr){.s = &streams[i], .timed = timed, .t0 = t0, .warm = warm, .win = win, .nwin = nwin};
      pthread_create(&t[i].th, NULL, thr_main, &t[i]);
   }
   memset(out, 0, sizeof(*out));
   for (int i = 0; i < n; i++) {
      pthread_join(t[i].th, NULL);
      gb_pass_merge(out, &t[i].pass);
      gb_pass_free(&t[i].pass);
   }
   free(t);
}

static void
finish_result(const struct gb_opts *o, const struct gb_stream_test *t, enum gb_mode mode, int depth,
              struct gb_pass *u, struct gb_pass *ti, double first_us, int units, const struct gb_check *chk)
{
   struct gb_result r;
   gb_result_begin(&r, o, mode, depth, NULL);
   gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
   if (u->failed || (ti && ti->failed)) {
      gb_result_finish(&r, "fail", NULL, "GPU wait timed out or submit failed");
      return;
   }
   if (!u->submits) {
      gb_result_finish(&r, "fail", NULL, "no completions in the measured windows");
      return;
   }
   gb_result_stream_metrics(&r, u, ti);
   if (first_us >= 0)
      gb_result_metric1(&r, "first_us", "us", true, first_us);
   if (t->derive) {
      struct gb_samples us = {0};
      gb_pass_rate(u, &us);
      t->derive(o, &r, &us);
      gb_samples_free(&us);
   }
   gb_result_end_metrics(&r);
   gb_json_obj_begin(&r.j, "counts");
   gb_json_int(&r.j, "submits", (int64_t)u->submits);
   if (mode != GB_MODE_QUEUE)
      gb_json_int(&r.j, mode == GB_MODE_PROCS ? "procs" : "queues", units);
   gb_json_obj_end(&r.j);
   if (o->verify && t->check_exempt) {
      gb_result_check_exempt(&r, t->check_exempt);
   } else if (chk && chk->done) {
      gb_result_check(&r, chk);
      if (!chk->valid) {
         gb_result_finish(&r, "fail", NULL, "output does not match the reference");
         return;
      }
   }
   gb_result_finish(&r, "ok", "us_per_submit", NULL);
}

/* --verify: poison, or check, each state on the queue its stream used. */
static void
verify_poison(struct gb_vk *vk, const struct gb_stream_test *t, void *const *states, int n)
{
   if (!t->poison)
      return;
   VkQueue first = vk->queues[0];
   for (int i = 0; i < n; i++) {
      vk->queues[0] = vk->queues[i];
      t->poison(vk, states[i]);
   }
   vk->queues[0] = first;
}

static void
verify_check(struct gb_vk *vk, const struct gb_stream_test *t, void *const *states, int n, struct gb_check *acc)
{
   if (!t->check)
      return;
   struct gb_check pass = {0};
   VkQueue first = vk->queues[0];
   for (int i = 0; i < n; i++) {
      struct gb_check c = {0};
      vk->queues[0] = vk->queues[i];
      t->check(vk, states[i], &c);
      gb_check_join(&pass, &c);
   }
   vk->queues[0] = first;
   gb_check_then(acc, &pass);
}

/* A child's output check after each pass (mode=procs with --verify). */
static int
check_put(int fd, const struct gb_check *c)
{
   uint32_t w[4] = {c->done, c->valid, c->crc, c->expected};
   return gb_write_all(fd, w, sizeof(w));
}

static int
check_get(int fd, struct gb_check *c)
{
   uint32_t w[4];
   if (gb_read_all(fd, w, sizeof(w)))
      return -1;
   *c = (struct gb_check){.done = w[0] != 0, .valid = w[1] != 0, .crc = w[2], .expected = w[3]};
   return 0;
}

/* Publish queue 0's clears to all workers, then wait on each worker before queue 0 reads back. */
static void
output_dependency(VkQueue queue, VkSemaphore semaphore, uint64_t value, bool signal)
{
   VkSemaphoreSubmitInfo sem = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = semaphore,
                                .value = value, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   VkSubmitInfo2 submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
   if (signal) {
      submit.signalSemaphoreInfoCount = 1;
      submit.pSignalSemaphoreInfos = &sem;
   } else {
      submit.waitSemaphoreInfoCount = 1;
      submit.pWaitSemaphoreInfos = &sem;
   }
   GB_VK_CHECK(vkQueueSubmit2(queue, 1, &submit, VK_NULL_HANDLE));
}

static void
run_step(const struct gb_stream_test *t, struct gb_stream *ss, int n, const struct gb_run_step *step,
         uint64_t start, struct gb_pass *p)
{
   uint64_t base[GB_MAX_QUEUES];
   if (t->reset_outputs && !start) {
      /* The streams share the first state's outputs, or (--verify) each owns its state's outputs. */
      bool own = n > 1 && ss[1].user != ss->user;
      for (int i = 0; i < (own ? n : 1); i++)
         t->reset_outputs(ss->vk, ss[i].user, own ? ss[i].depth : n * ss->depth);
      if (n > 1) {
         output_dependency(ss[0].queue, ss[0].tl, ++ss[0].value, true);
         for (int i = 1; i < n; i++)
            output_dependency(ss[i].queue, ss[0].tl, ss[0].value, false);
      }
   }
   for (int i = 0; i < n; i++) base[i] = ss[i].value;
   if (!start) start = gb_now_ns() + (n > 1 ? 20000000ull : 0);
   if (n == 1)
      gb_stream_run(ss, step->timed, start, step->warm_ns, step->nwin, step->win_ns, p);
   else
      run_threads(ss, n, step->timed, start, step->warm_ns, step->nwin, step->win_ns, p);
   if (!t->check_output || p->failed) return;
   for (int i = 1; i < n; i++)
      output_dependency(ss[0].queue, ss[i].tl, ss[i].value, false);
   if (step->warm_only) return;
   for (int i = 0; i < n; i++) {
      uint64_t used = ss[i].value - base[i];
      for (int slot = 0; slot < ss[i].depth && (uint64_t)slot < used; slot++) {
         struct gb_check check = {0};
         t->check_output(ss->vk, ss[i].user, ss[i].first_output + slot, &check);
         gb_merge_check(&p->check, &check);
      }
   }
}

static int
run_child(const struct gb_opts *o, const struct gb_stream_test *t)
{
   struct gb_vk vk;
   if (gb_vk_create(&vk, o->device, 1))
      return 1;
   char err[256] = "";
   void *st = t->setup(&vk, o, err, sizeof(err));
   if (!st) {
      gb_log("child setup failed: %s", err);
      return 1;
   }
   struct gb_stream s;
   gb_stream_init(&s, &vk, 0, 1, t->record, t->done, st);
   if (t->parts)
      gb_stream_set_parts(&s, t->parts(st), t->record_part);
   s.record_output = t->record_output;
   struct gb_pass prime;
   struct gb_run_step prime_step = {.nwin = 1, .win_ns = 30000000ull};
   run_step(t, &s, 1, &prime_step, 0, &prime); /* build contexts before READY */
   bool prime_failed = prime.failed || (prime.check.done && !prime.check.valid);
   gb_pass_free(&prime);
   if (prime_failed) return 1;
   /* With --verify, the checks after each pass report a mismatch to the parent. */
   if (t->check && !o->verify) {
      struct gb_check chk = {0};
      t->check(&vk, st, &chk);
      if (chk.done && !chk.valid) {
         gb_log("child output does not match the reference");
         return 1;
      }
   }
   /* Poison outside the parent's start-time margin, before READY and after each pass. */
   if (o->verify)
      verify_poison(&vk, t, &st, 1);
   gb_child_ready();
   struct gb_run_step step;
   bool stopped = false;
   for (int i = 0; gb_run_step(o, o->timestamps && !t->no_timed, t->reset_outputs != NULL, i, &step); i++) {
      if (t->reset_outputs) {
         t->reset_outputs(&vk, st, 1);
         gb_child_ready();
      }
      uint64_t t0 = gb_child_recv_u64();
      if (!t0) { stopped = true; break; }
      struct gb_pass p;
      run_step(t, &s, 1, &step, t0, &p);
      gb_pass_put(1, &p);
      if (o->verify && t->check) {
         struct gb_check c = {0};
         if (!p.failed)
            verify_check(&vk, t, &st, 1, &c);
         check_put(1, &c);
         verify_poison(&vk, t, &st, 1);
      }
      gb_pass_free(&p);
   }
   if (!stopped) gb_child_recv_u64(); /* parent has collected the final window */
   gb_stream_finish(&s);
   t->teardown(&vk, st);
   gb_vk_destroy(&vk);
   return 0;
}

static void
run_procs(const struct gb_opts *o, const struct gb_stream_test *t, const int *depths, int nd)
{
   for (int di = 0; di < nd; di++) {
      int n = depths[di];
      struct gb_child *ch = calloc(n, sizeof(*ch));
      if (gb_spawn_children(o, n, ch)) {
         gb_result_simple(o, GB_MODE_PROCS, n, NULL, "fail", "child process failed to start or set up");
         for (int i = 0; i < n; i++)
            if (ch[i].pid)
               gb_child_reap(&ch[i]);
         free(ch);
         continue;
      }
      struct gb_pass u = {0}, ti = {0};
      struct gb_check chk = {0};
      const bool do_timed = o->timestamps && !t->no_timed;
      bool bad = false;
      if (t->reset_outputs) {
         /* Private outputs: the children check each slot themselves. */
         bad = gb_measure_children(o, ch, n, do_timed, true, &u, &ti) != 0;
      } else {
         for (int pass = 0; pass < (do_timed ? 2 : 1); pass++) {
            uint64_t t0 = gb_now_ns() + 50000000ull;
            for (int i = 0; i < n; i++)
               gb_child_send_u64(&ch[i], t0);
            struct gb_check pass_chk = {0};
            for (int i = 0; i < n; i++) {
               struct gb_pass p;
               if (gb_pass_get(ch[i].from_child, &p)) {
                  bad = true;
                  continue;
               }
               gb_pass_merge(pass ? &ti : &u, &p);
               gb_pass_free(&p);
               struct gb_check c;
               if (o->verify && t->check && check_get(ch[i].from_child, &c))
                  bad = true;
               else if (o->verify && t->check)
                  gb_check_join(&pass_chk, &c);
            }
            gb_check_then(&chk, &pass_chk);
         }
      }
      for (int i = 0; i < n; i++) {
         gb_child_send_u64(&ch[i], 0);
         gb_child_reap(&ch[i]);
      }
      if (bad)
         u.failed = true;
      gb_merge_check(&chk, &u.check);
      gb_merge_check(&chk, &ti.check);
      finish_result(o, t, GB_MODE_PROCS, n, &u, do_timed ? &ti : NULL, -1, n, &chk);
      gb_pass_free(&u);
      gb_pass_free(&ti);
      free(ch);
   }
}

int
gb_run_stream_test(const struct gb_opts *o, const struct gb_stream_test *t)
{
   if (!gb_check_params(o, t->known_params)) {
      gb_result_simple(o, o->mode, 0, NULL, "fail", "unknown parameter");
      return 1;
   }
   if (o->child)
      return run_child(o, t);
   const int *depths = o->ndepths ? o->depths : t->default_depths;
   int nd = o->ndepths ? o->ndepths : t->ndefault;


   if (o->mode == GB_MODE_PROCS) {
      run_procs(o, t, depths, nd);
      return 0;
   }

   int need = 1;
   if (o->mode == GB_MODE_QUEUES && !t->single_queue)
      for (int i = 0; i < nd; i++)
         need = depths[i] > need ? depths[i] : need;
   int have = gb_vk_probe_queue_count(o->device);
   struct gb_vk vk;
   gb_vk_create(&vk, o->device, need < have ? need : have);
   char err[256] = "";
   void *st = t->setup(&vk, o, err, sizeof(err));
   if (!st) {
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", err[0] ? err : "setup failed");
      gb_vk_destroy(&vk);
      return 0;
   }
   /* Each checked output has one writer. Some workloads also have
    * mutable attachments or queries that cannot be shared without checks. */
   bool separate_states = o->verify || t->per_queue_state;
   void **states = calloc(vk.nqueues, sizeof(*states));
   int nstates = 1;
   states[0] = st;
   if (separate_states && o->mode == GB_MODE_QUEUES && !t->single_queue) {
      VkQueue first_queue = vk.queues[0];
      for (; nstates < vk.nqueues; nstates++) {
         /* Run setup uploads and transitions on the queue that will use them. */
         vk.queues[0] = vk.queues[nstates];
         states[nstates] = t->setup(&vk, o, err, sizeof(err));
         if (!states[nstates])
            gb_die("setup for queue %d failed: %s", nstates, err);
      }
      vk.queues[0] = first_queue;
   }
   bool first = t->report_first;
   const bool do_timed = o->timestamps && !t->no_timed;
   for (int di = 0; di < nd; di++) {
      int n = depths[di];
      struct gb_pass u = {0}, ti = {0};
      struct gb_check chk = {0};
      double first_us = -1;
      bool multi = o->mode == GB_MODE_QUEUES;
      if (multi && n > 1 && t->single_queue) {
         gb_result_simple(o, o->mode, n, NULL, "skip", "workload uses shared single-queue resources");
         continue;
      }
      if (multi && n > vk.nqueues) {
         char why[96];
         snprintf(why, sizeof(why), "device has %d queue(s)", (int)vk.family_queue_count);
         gb_result_simple(o, o->mode, n, NULL, "skip", why);
         continue;
      }
      int streams = multi ? n : 1;
      struct gb_stream *ss = calloc(streams, sizeof(*ss));
      for (int i = 0; i < streams; i++) {
         void *stream_state = separate_states ? states[i] : st;
         gb_stream_init(&ss[i], &vk, i, multi ? 1 : n, t->record, t->done, stream_state);
         if (t->parts)
            gb_stream_set_parts(&ss[i], t->parts(stream_state), t->record_part);
         ss[i].record_output = t->record_output;
         ss[i].first_output = separate_states ? 0 : i;
      }
      if (!multi && first) {
         first_us = gb_stream_once(ss);
         first = false;
      }
      struct gb_run_step step;
      for (int ix = 0; gb_run_step(o, do_timed, t->reset_outputs != NULL, ix, &step); ix++) {
         struct gb_pass p;
         if (o->verify)
            verify_poison(&vk, t, states, streams);
         run_step(t, ss, streams, &step, 0, &p);
         if (o->verify && !p.failed)
            verify_check(&vk, t, states, streams, &chk);
         gb_collect_step(step.timed ? &ti : &u, &p, &step);
         if (u.failed || ti.failed) break;
      }
      for (int i = 0; i < streams; i++) gb_stream_finish(&ss[i]);
      free(ss);
      gb_merge_check(&chk, &u.check);
      gb_merge_check(&chk, &ti.check);
      if (t->check && !o->verify && !u.failed && !ti.failed) {
         if (t->per_queue_state && streams > 1)
            verify_check(&vk, t, states, streams, &chk);
         else
            t->check(&vk, st, &chk);
      }
      finish_result(o, t, o->mode, n, &u, do_timed ? &ti : NULL, first_us, n, &chk);
      gb_pass_free(&u);
      gb_pass_free(&ti);
   }
   for (int i = 0; i < nstates; i++)
      t->teardown(&vk, states[i]);
   free(states);
   gb_vk_destroy(&vk);
   return 0;
}
