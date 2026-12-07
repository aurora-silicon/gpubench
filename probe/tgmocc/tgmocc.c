// SPDX-License-Identifier: GPL-2.0-only
/* tgmocc: how many workgroups are resident on the GPU at once, as a function of
 * the threadgroup (shared) memory each one declares. Each workgroup bumps a
 * live counter on entry, records the maximum, spins, and leaves; with many more
 * workgroups dispatched than fit, the maximum is the resident count.
 *
 * Usage: gpubench-tgmocc <spv> <wg_threads> <groups> <spin> <bytes>...
 * Prints CSV: bytes, max resident workgroups, workgroups completed, product. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)

static void *read_file(const char *path, size_t *len)
{
   FILE *f = fopen(path, "rb");
   if (!f) { perror(path); exit(1); }
   fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
   void *d = malloc(*len);
   if (fread(d, 1, *len, f) != *len) exit(1);
   fclose(f);
   return d;
}

int main(int argc, char **argv)
{
   if (argc < 6) {
      fprintf(stderr, "usage: %s spv wg groups spin bytes...\n", argv[0]);
      return 1;
   }
   uint32_t wg = atoi(argv[2]), groups = atoi(argv[3]), spin = atoi(argv[4]);

   VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
   VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
   VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 1; VkPhysicalDevice pd;
   VkResult er = vkEnumeratePhysicalDevices(inst, &n, &pd);
   if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || n == 0) {
      fprintf(stderr, "no Vulkan physical device (%d)\n", er);
      return 1;
   }
   VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
   fprintf(stderr, "device: %s maxShared=%u\n", props.deviceName,
           props.limits.maxComputeSharedMemorySize);

   float prio = 1;
   VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio};
   VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
   VkDevice dev; CK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

   VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 16,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
   VkBuffer buf; CK(vkCreateBuffer(dev, &bci, NULL, &buf));
   VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
   VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   uint32_t mt = 0;
   for (; mt < mp.memoryTypeCount; ++mt) {
      VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      if ((mr.memoryTypeBits & (1u << mt)) &&
          (mp.memoryTypes[mt].propertyFlags & want) == want)
         break;
   }
   if (mt == mp.memoryTypeCount) {
      fprintf(stderr, "no HOST_VISIBLE|HOST_COHERENT memory type for the counter buffer\n");
      return 1;
   }
   VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt};
   VkDeviceMemory mem; CK(vkAllocateMemory(dev, &mai, NULL, &mem));
   CK(vkBindBufferMemory(dev, buf, mem, 0));
   uint32_t *map; CK(vkMapMemory(dev, mem, 0, 16, 0, (void **)&map));

   VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
      VK_SHADER_STAGE_COMPUTE_BIT};
   VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &b};
   VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dl, NULL, &dsl));
   VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
   VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr};
   VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
   VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
   VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
   VkDescriptorSetAllocateInfo dsa = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
   VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dsa, &ds));
   VkDescriptorBufferInfo dbi = {buf, 0, 16};
   VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &dbi};
   vkUpdateDescriptorSets(dev, 1, &w, 0, NULL);

   size_t len; void *code = read_file(argv[1], &len);
   VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = len, .pCode = code};
   VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, NULL, &sm));

   VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
   VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
   VkCommandBufferAllocateInfo cba = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
   VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cba, &cb));
   VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));

   printf("bytes,max_resident,done,bytes_x_resident\n");
   for (int a = 5; a < argc; ++a) {
      uint32_t bytes = atoi(argv[a]);
      uint32_t words = bytes / 4 ? bytes / 4 : 1;
      uint32_t spec[2] = {wg, words};
      VkSpecializationMapEntry me[2] = {{0, 0, 4}, {1, 4, 4}};
      VkSpecializationInfo si = {2, me, 8, spec};
      VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm,
                   .pName = "main", .pSpecializationInfo = &si},
         .layout = pl};
      VkPipeline pipe; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

      uint32_t best = 0, done = 0;
      for (int rep = 0; rep < 3; ++rep) {
         memset(map, 0, 16);
         VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
         CK(vkBeginCommandBuffer(cb, &bi));
         vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
         vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
         vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &spin);
         vkCmdDispatch(cb, groups, 1, 1);
         VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
         vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
         CK(vkEndCommandBuffer(cb));
         VkSubmitInfo sub = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
            .pCommandBuffers = &cb};
         CK(vkQueueSubmit(q, 1, &sub, fence));
         CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
         CK(vkResetFences(dev, 1, &fence));
         if (map[1] > best) best = map[1];
         done = map[3];
      }
      printf("%u,%u,%u,%u\n", bytes, best, done, bytes * best);
      fflush(stdout);
      vkDestroyPipeline(dev, pipe, NULL);
   }
   return 0;
}
