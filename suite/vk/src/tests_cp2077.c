// SPDX-License-Identifier: GPL-2.0-only
/* Cyberpunk 2077 representative GPU driver & compiler microbenchmarks:
 *   1. compute.volumetric_fog       (4x4x4 froxel fog: dense 3D+2D masked sampling, 64B light records, preamble)
 *   2. compute.tiled_lighting       (8x8 3-ray Hi-Z depth march + tiled lights, direct & pure-SSBO chained)
 *   3. render.gbuf_opaque           (4-MRT R10G10B10A2x2+RGBA8+RG16F+D32F, 2D textureGrad, cross-branch hoist, pass split)
 *   4. render.depth_clear_load      (D32F/D16 depth clear + full-area depth-only LOAD_OP_LOAD, same_cb & multi_cb)
 *   5. render.disjoint_att_barriers (disjoint color passes + COLOR_ATTACHMENT barriers, UAB heap & CDM-feed USC check)
 *   6. desc.pool_churn              (Vulkan-only: linear VkDescriptorPool reset/alloc/update churn + GPU verify) */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gb_games_ref.h"
#include "gb_vk.h"
#include "shaders.h"
#include "tests.h"

static bool
parse_cp_res(const char *s, uint32_t *w, uint32_t *h)
{
   if (!strcmp(s, "t2")) *w = 2560, *h = 1600;
   else if (!strcmp(s, "1080p")) *w = 1920, *h = 1080;
   else if (!strcmp(s, "half")) *w = 1280, *h = 800;
   else if (!strcmp(s, "2048")) *w = 2048, *h = 2048;
   else if (!strcmp(s, "small")) *w = 256, *h = 128;
   else return false;
   return true;
}

static uint32_t
cp_find_mem_type(struct gb_vk *vk, uint32_t type_bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < vk->memprops.memoryTypeCount; i++) {
      if ((type_bits & (1u << i)) &&
          (vk->memprops.memoryTypes[i].propertyFlags & want) == want)
         return i;
   }
   gb_die("no matching memory type (bits=0x%x want=0x%x)", type_bits, want);
   return 0;
}

static VkSampler
cp_make_sampler(struct gb_vk *vk, VkSamplerAddressMode addr)
{
   VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = addr,
      .addressModeV = addr,
      .addressModeW = addr,
      .maxLod = 0.0f,
   };
   VkSampler smp = VK_NULL_HANDLE;
   GB_VK_CHECK(vkCreateSampler(vk->dev, &sci, NULL, &smp));
   return smp;
}

static void
cp_mem_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a,
               VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a)
{
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_s, .srcAccessMask = src_a,
      .dstStageMask = dst_s, .dstAccessMask = dst_a,
   };
   VkDependencyInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1, .pMemoryBarriers = &mb,
   };
   vkCmdPipelineBarrier2(cb, &di);
}

static void
cp_upload_img2d(struct gb_vk *vk, struct gb_img *im, const void *src, size_t bpp,
                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access, VkImageLayout dst_layout)
{
   size_t bytes = (size_t)im->w * im->h * bpp;
   struct gb_buf stg;
   gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &stg);
   memcpy(stg.map, src, bytes);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   gb_img_barrier(cb, im->img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
   VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .imageExtent = {im->w, im->h, 1}};
   vkCmdCopyBufferToImage(cb, stg.buf, im->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
   gb_img_barrier(cb, im->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dst_layout,
                  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, dst_stage, dst_access);
   gb_oneshot_end(vk, cb);
   gb_buf_destroy(vk, &stg);
}

struct cp_img3d {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
   uint32_t w, h, d;
   VkFormat fmt;
};

static void
cp_img3d_create(struct gb_vk *vk, uint32_t w, uint32_t h, uint32_t d, VkFormat fmt,
                VkImageUsageFlags usage, struct cp_img3d *im)
{
   memset(im, 0, sizeof(*im));
   im->w = w; im->h = h; im->d = d; im->fmt = fmt;
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = fmt,
      .extent = {w, h, d},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   GB_VK_CHECK(vkCreateImage(vk->dev, &ici, NULL, &im->img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(vk->dev, im->img, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = cp_find_mem_type(vk, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   GB_VK_CHECK(vkAllocateMemory(vk->dev, &mai, NULL, &im->mem));
   GB_VK_CHECK(vkBindImageMemory(vk->dev, im->img, im->mem, 0));
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = im->img,
      .viewType = VK_IMAGE_VIEW_TYPE_3D,
      .format = fmt,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   GB_VK_CHECK(vkCreateImageView(vk->dev, &ivci, NULL, &im->view));
}

static void
cp_img3d_destroy(struct gb_vk *vk, struct cp_img3d *im)
{
   if (im->view) vkDestroyImageView(vk->dev, im->view, NULL);
   if (im->img) vkDestroyImage(vk->dev, im->img, NULL);
   if (im->mem) vkFreeMemory(vk->dev, im->mem, NULL);
   memset(im, 0, sizeof(*im));
}

static void
cp_img3d_readback(struct gb_vk *vk, const struct cp_img3d *im, VkImageLayout cur_layout, void *dst, size_t bpp)
{
   size_t bytes = (size_t)im->w * im->h * im->d * bpp;
   struct gb_buf stg;
   gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &stg);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   gb_img_barrier(cb, im->img, cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
   VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .imageExtent = {im->w, im->h, im->d}};
   vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1, &r);
   gb_copy_to_host_barrier(cb, stg.buf, bytes);
   gb_img_barrier(cb, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_layout,
                  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   gb_oneshot_end(vk, cb);
   memcpy(dst, stg.map, bytes);
   gb_buf_destroy(vk, &stg);
}

static void
cp_depth_readback(struct gb_vk *vk, const struct gb_img *im, void *dst, size_t bpp)
{
   size_t bytes = (size_t)im->w * im->h * bpp;
   struct gb_buf stg;
   gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &stg);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   VkImageMemoryBarrier2 b1 = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = im->img,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo d1 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                          .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b1};
   vkCmdPipelineBarrier2(cb, &d1);
   VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                          .imageExtent = {im->w, im->h, 1}};
   vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1, &r);
   gb_copy_to_host_barrier(cb, stg.buf, bytes);
   VkImageMemoryBarrier2 b2 = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = im->img,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo d2 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                          .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b2};
   vkCmdPipelineBarrier2(cb, &d2);
   gb_oneshot_end(vk, cb);
   memcpy(dst, stg.map, bytes);
   gb_buf_destroy(vk, &stg);
}

/* ==================== 1. compute.volumetric_fog ==================== */

struct cp_fog_output {
   struct cp_img3d vol;
   VkDescriptorSet set;
};

struct cp_fog_state {
   uint32_t wx, wy, wz, nlights;
   struct gb_buf ubo, lights_buf;
   struct cp_img3d noise_tex;
   struct gb_img shadow_tex, lut_tex;
   VkSampler smp_rep, smp_clamp;
   VkDescriptorSetLayout dsl;
   VkDescriptorPool dpool;
   VkPipelineLayout layout;
   VkPipeline pipe;
   struct cp_fog_output *outputs;
   int output_count;
   /* CPU copies for reference verification. */
   float ubo_cpu[64 * 4];
   struct gb_cp_fog_light lights_cpu[GB_CP_FOG_MAX_LIGHTS];
   uint8_t *noise_cpu;
   float *shadow_cpu;
   uint16_t *lut_cpu;
};

static bool
parse_fog_grid(const char *s, uint32_t *wx, uint32_t *wy, uint32_t *wz)
{
   if (!strcmp(s, "full")) { *wx = 320; *wy = 200; *wz = 96; return true; }
   if (!strcmp(s, "half")) { *wx = 160; *wy = 100; *wz = 48; return true; }
   return false;
}

static void *
cp_fog_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   uint32_t wx = 0, wy = 0, wz = 0;
   const char *grid_s = gb_param(o, "grid", "half");
   if (!parse_fog_grid(grid_s, &wx, &wy, &wz)) {
      snprintf(err, n, "bad grid %s (full|half)", grid_s);
      return NULL;
   }
   long lights = gb_param_int(o, "lights", 12);
   if (lights < 1 || lights > (long)GB_CP_FOG_MAX_LIGHTS) {
      snprintf(err, n, "lights must be 1..%u", GB_CP_FOG_MAX_LIGHTS);
      return NULL;
   }
   struct cp_fog_state *st = calloc(1, sizeof(*st));
   st->wx = wx; st->wy = wy; st->wz = wz; st->nlights = (uint32_t)lights;
   st->noise_cpu = malloc(32u * 32u * 16u * 4u);
   st->shadow_cpu = malloc(128u * 128u * sizeof(float));
   st->lut_cpu = malloc(64u * 64u * 4u * sizeof(uint16_t));
   gb_cp_fog_fill_inputs(st->ubo_cpu, st->lights_cpu, st->noise_cpu, st->shadow_cpu, st->lut_cpu);

   gb_buf_create(vk, sizeof(st->ubo_cpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &st->ubo);
   memcpy(st->ubo.map, st->ubo_cpu, sizeof(st->ubo_cpu));
   gb_buf_create(vk, sizeof(st->lights_cpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 false, &st->lights_buf);
   gb_buf_upload(vk, st->lights_cpu, &st->lights_buf, sizeof(st->lights_cpu));

   cp_img3d_create(vk, 32, 32, 16, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->noise_tex);
   {
      size_t bytes = 32u * 32u * 16u * 4u;
      struct gb_buf stg;
      gb_buf_create(vk, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &stg);
      memcpy(stg.map, st->noise_cpu, bytes);
      VkCommandBuffer cb = gb_oneshot_begin(vk);
      gb_img_barrier(cb, st->noise_tex.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                             .imageExtent = {32, 32, 16}};
      vkCmdCopyBufferToImage(cb, stg.buf, st->noise_tex.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
      gb_img_barrier(cb, st->noise_tex.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      gb_oneshot_end(vk, cb);
      gb_buf_destroy(vk, &stg);
   }

   gb_img_create(vk, 128, 128, VK_FORMAT_R32_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->shadow_tex);
   cp_upload_img2d(vk, &st->shadow_tex, st->shadow_cpu, sizeof(float),
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

   gb_img_create(vk, 64, 64, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->lut_tex);
   cp_upload_img2d(vk, &st->lut_tex, st->lut_cpu, 8,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

   st->smp_rep = cp_make_sampler(vk, VK_SAMPLER_ADDRESS_MODE_REPEAT);
   st->smp_clamp = cp_make_sampler(vk, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

   VkDescriptorSetLayoutBinding bs[6] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = bs};
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->dsl));

   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
   VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &st->dsl,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout));

   VkShaderModule sm = gb_shader(vk, GB_SPV(cp_fog_comp));
   VkComputePipelineCreateInfo cci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"},
      .layout = st->layout};
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cci, NULL, &st->pipe));
   vkDestroyShaderModule(vk->dev, sm, NULL);
   return st;
}

static void
cp_fog_free_outputs(struct gb_vk *vk, struct cp_fog_state *st)
{
   if (st->dpool) {
      vkDestroyDescriptorPool(vk->dev, st->dpool, NULL);
      st->dpool = VK_NULL_HANDLE;
   }
   for (int i = 0; i < st->output_count; i++)
      cp_img3d_destroy(vk, &st->outputs[i].vol);
   free(st->outputs);
   st->outputs = NULL;
   st->output_count = 0;
}

static void
cp_fog_reset(struct gb_vk *vk, void *p, int count)
{
   struct cp_fog_state *st = p;
   if (st->output_count != count) {
      cp_fog_free_outputs(vk, st);
      st->outputs = calloc((size_t)count, sizeof(*st->outputs));
      st->output_count = count;
      VkDescriptorPoolSize ps[4] = {
         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, (uint32_t)count},
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)count},
         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (uint32_t)count * 3u},
         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (uint32_t)count},
      };
      VkDescriptorPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = (uint32_t)count, .poolSizeCount = 4, .pPoolSizes = ps};
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &pci, NULL, &st->dpool));
      for (int i = 0; i < count; i++) {
         struct cp_fog_output *out = &st->outputs[i];
         cp_img3d_create(vk, st->wx, st->wy, st->wz, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         &out->vol);
         VkDescriptorSetAllocateInfo sai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = st->dpool, .descriptorSetCount = 1, .pSetLayouts = &st->dsl};
         GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &sai, &out->set));
         VkDescriptorBufferInfo bi_u = {st->ubo.buf, 0, VK_WHOLE_SIZE};
         VkDescriptorBufferInfo bi_l = {st->lights_buf.buf, 0, VK_WHOLE_SIZE};
         VkDescriptorImageInfo ii_n = {st->smp_rep, st->noise_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorImageInfo ii_s = {st->smp_clamp, st->shadow_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorImageInfo ii_lut = {st->smp_clamp, st->lut_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorImageInfo ii_dst = {VK_NULL_HANDLE, out->vol.view, VK_IMAGE_LAYOUT_GENERAL};
         VkWriteDescriptorSet wr[6] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 0,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_u},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 1,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_l},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 2,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 3,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_s},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 4,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_lut},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 5,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii_dst},
         };
         vkUpdateDescriptorSets(vk->dev, 6, wr, 0, NULL);
      }
   }
   /* Poison outputs to 1e6f (well above the shader's clamped [0, 4] range, whether
    * stored as fp16 +Inf 0x7c00 or clamped to 65504.0 0x7bff) before each window. */
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   VkClearColorValue poison = {.float32 = {1e6f, 1e6f, 1e6f, 1e6f}};
   VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   for (int i = 0; i < count; i++) {
      VkImage img = st->outputs[i].vol.img;
      gb_img_barrier(cb, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
      vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &poison, 1, &range);
      gb_img_barrier(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   }
   gb_oneshot_end(vk, cb);
}

static void
cp_fog_teardown(struct gb_vk *vk, void *p)
{
   struct cp_fog_state *st = p;
   vkDestroyPipeline(vk->dev, st->pipe, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout, NULL);
   cp_fog_free_outputs(vk, st);
   vkDestroyDescriptorSetLayout(vk->dev, st->dsl, NULL);
   vkDestroySampler(vk->dev, st->smp_rep, NULL);
   vkDestroySampler(vk->dev, st->smp_clamp, NULL);
   gb_img_destroy(vk, &st->lut_tex);
   gb_img_destroy(vk, &st->shadow_tex);
   cp_img3d_destroy(vk, &st->noise_tex);
   gb_buf_destroy(vk, &st->lights_buf);
   gb_buf_destroy(vk, &st->ubo);
   free(st->noise_cpu);
   free(st->shadow_cpu);
   free(st->lut_cpu);
   free(st);
}

static void
cp_fog_record(void *p, VkCommandBuffer cb, int output)
{
   struct cp_fog_state *st = p;
   uint32_t pc[4] = {st->wx, st->wy, st->wz, st->nlights};
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->layout, 0, 1, &st->outputs[output].set, 0, NULL);
   vkCmdPushConstants(cb, st->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
   vkCmdDispatch(cb, (st->wx + 3u) / 4u, (st->wy + 3u) / 4u, (st->wz + 3u) / 4u);
}

static void
cp_fog_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t wx = 160, wy = 100, wz = 48;
   parse_fog_grid(gb_param(o, "grid", "half"), &wx, &wy, &wz);
   gb_derive_rate(r, "mvox_s", "Mfroxel/s", us, (double)wx * wy * wz);
}

static void
cp_fog_check(struct gb_vk *vk, void *p, int output, struct gb_check *chk)
{
   struct cp_fog_state *st = p;
   size_t bytes = (size_t)st->wx * st->wy * st->wz * 8u;
   uint16_t *got = malloc(bytes);
   if (!got) gb_die("volumetric_fog readback alloc failed");
   cp_img3d_readback(vk, &st->outputs[output].vol, VK_IMAGE_LAYOUT_GENERAL, got, 8u);
   gb_cp_fog_check(chk, got, st->wx, st->wy, st->wz, st->nlights,
                   st->ubo_cpu, st->lights_cpu, st->noise_cpu, st->shadow_cpu, st->lut_cpu);
   free(got);
}

static const char *const cp_fog_params[] = {"grid", "lights", NULL};
static const struct gb_stream_test t_compute_volumetric_fog = {
   .name = "compute.volumetric_fog",
   .known_params = cp_fog_params,
   .default_depths = {1, 4}, .ndefault = 2,
   .setup = cp_fog_setup,
   .teardown = cp_fog_teardown,
   .reset_outputs = cp_fog_reset,
   .record_output = cp_fog_record,
   .derive = cp_fog_derive,
   .check_output = cp_fog_check,
};

int gb_run_compute_volumetric_fog(const struct gb_opts *o)
{
   return gb_run_stream_test(o, &t_compute_volumetric_fog);
}

/* ==================== 2. compute.tiled_lighting ==================== */

#define CP_LIGHT_SEED 0x37u

struct cp_light_output {
   struct gb_img hdr;
   struct gb_buf tile_masks;
   VkDescriptorSet set_light;
   VkDescriptorSet set_classify;
};

struct cp_light_state {
   uint32_t w, h, tx, ty, steps;
   bool chained;
   struct gb_img depth_tex, norm_tex, albedo_tex;
   struct gb_buf lights_buf;
   VkSampler smp;
   VkDescriptorSetLayout dsl_light, dsl_classify;
   VkDescriptorPool dpool;
   VkPipelineLayout layout_light, layout_classify;
   VkPipeline pipe_light, pipe_classify;
   struct cp_light_output *outputs;
   int output_count;
   /* CPU reference data. */
   float *depth_cpu;
   uint8_t *norm_cpu, *albedo_cpu;
   float lights_cpu[GB_CP_LIGHT_COUNT * 8u];
   uint32_t *masks_cpu;
};

static void *
cp_light_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "t2");
   const char *mode_s = gb_param(o, "mode", "direct");
   long steps = gb_param_int(o, "steps", 16);
   uint32_t w = 0, h = 0;
   if (!parse_cp_res(res_s, &w, &h) || !strcmp(res_s, "small") || !strcmp(res_s, "2048")) {
      snprintf(err, n, "bad res %s (t2|1080p|half)", res_s);
      return NULL;
   }
   bool chained = false;
   if (!strcmp(mode_s, "direct")) chained = false;
   else if (!strcmp(mode_s, "chained")) chained = true;
   else {
      snprintf(err, n, "mode must be direct or chained");
      return NULL;
   }
   if (steps < 4 || steps > 64) {
      snprintf(err, n, "steps must be 4..64");
      return NULL;
   }
   struct cp_light_state *st = calloc(1, sizeof(*st));
   st->w = w; st->h = h; st->tx = (w + 7u) >> 3; st->ty = (h + 7u) >> 3;
   st->steps = (uint32_t)steps; st->chained = chained;

   st->depth_cpu = malloc(256u * 256u * sizeof(float));
   st->norm_cpu = malloc(256u * 256u * 4u);
   st->albedo_cpu = malloc(256u * 256u * 4u);
   st->masks_cpu = malloc((size_t)st->tx * st->ty * sizeof(uint32_t));
   gb_cp_light_fill_inputs(st->depth_cpu, st->norm_cpu, st->albedo_cpu, st->lights_cpu,
                           st->masks_cpu, st->tx, st->ty, CP_LIGHT_SEED);

   gb_img_create(vk, 256, 256, VK_FORMAT_R32_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->depth_tex);
   cp_upload_img2d(vk, &st->depth_tex, st->depth_cpu, sizeof(float),
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   gb_img_create(vk, 256, 256, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->norm_tex);
   cp_upload_img2d(vk, &st->norm_tex, st->norm_cpu, 4u,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   gb_img_create(vk, 256, 256, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->albedo_tex);
   cp_upload_img2d(vk, &st->albedo_tex, st->albedo_cpu, 4u,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

   gb_buf_create(vk, sizeof(st->lights_cpu),
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, &st->lights_buf);
   gb_buf_upload(vk, st->lights_cpu, &st->lights_buf, sizeof(st->lights_cpu));
   st->smp = cp_make_sampler(vk, VK_SAMPLER_ADDRESS_MODE_REPEAT);

   VkDescriptorSetLayoutBinding bl[6] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = bl};
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->dsl_light));
   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
   VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &st->dsl_light,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout_light));
   VkShaderModule sm = gb_shader(vk, GB_SPV(cp_light_comp));
   VkComputePipelineCreateInfo cci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"},
      .layout = st->layout_light};
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cci, NULL, &st->pipe_light));
   vkDestroyShaderModule(vk->dev, sm, NULL);

   if (chained) {
      VkDescriptorSetLayoutBinding bc[2] = {
         {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
         {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      };
      VkDescriptorSetLayoutCreateInfo dcic = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bc};
      GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dcic, NULL, &st->dsl_classify));
      VkPipelineLayoutCreateInfo lcic = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &st->dsl_classify,
         .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
      GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lcic, NULL, &st->layout_classify));
      VkShaderModule smc = gb_shader(vk, GB_SPV(cp_light_classify_comp));
      VkComputePipelineCreateInfo ccic = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = smc, .pName = "main"},
         .layout = st->layout_classify};
      GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &ccic, NULL, &st->pipe_classify));
      vkDestroyShaderModule(vk->dev, smc, NULL);
   }
   return st;
}

static void
cp_light_free_outputs(struct gb_vk *vk, struct cp_light_state *st)
{
   if (st->dpool) {
      vkDestroyDescriptorPool(vk->dev, st->dpool, NULL);
      st->dpool = VK_NULL_HANDLE;
   }
   for (int i = 0; i < st->output_count; i++) {
      gb_img_destroy(vk, &st->outputs[i].hdr);
      gb_buf_destroy(vk, &st->outputs[i].tile_masks);
   }
   free(st->outputs);
   st->outputs = NULL;
   st->output_count = 0;
}

static void
cp_light_reset(struct gb_vk *vk, void *p, int count)
{
   struct cp_light_state *st = p;
   size_t mask_bytes = (size_t)st->tx * st->ty * sizeof(uint32_t);
   if (st->output_count != count) {
      cp_light_free_outputs(vk, st);
      st->outputs = calloc((size_t)count, sizeof(*st->outputs));
      st->output_count = count;
      uint32_t nsets = st->chained ? (uint32_t)count * 2u : (uint32_t)count;
      VkDescriptorPoolSize ps[3] = {
         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (uint32_t)count * 3u},
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)count * (st->chained ? 4u : 2u)},
         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (uint32_t)count},
      };
      VkDescriptorPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = nsets, .poolSizeCount = 3, .pPoolSizes = ps};
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &pci, NULL, &st->dpool));
      for (int i = 0; i < count; i++) {
         struct cp_light_output *out = &st->outputs[i];
         gb_img_create(vk, st->w, st->h, VK_FORMAT_R16G16B16A16_SFLOAT,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       &out->hdr);
         gb_buf_create(vk, mask_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       false, &out->tile_masks);
         if (!st->chained)
            gb_buf_upload(vk, st->masks_cpu, &out->tile_masks, mask_bytes);

         VkDescriptorSetAllocateInfo sai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = st->dpool, .descriptorSetCount = 1, .pSetLayouts = &st->dsl_light};
         GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &sai, &out->set_light));
         VkDescriptorImageInfo ii_d = {st->smp, st->depth_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorImageInfo ii_n = {st->smp, st->norm_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorImageInfo ii_a = {st->smp, st->albedo_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorBufferInfo bi_m = {out->tile_masks.buf, 0, VK_WHOLE_SIZE};
         VkDescriptorBufferInfo bi_l = {st->lights_buf.buf, 0, VK_WHOLE_SIZE};
         VkDescriptorImageInfo ii_o = {VK_NULL_HANDLE, out->hdr.view, VK_IMAGE_LAYOUT_GENERAL};
         VkWriteDescriptorSet wr[6] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_light, .dstBinding = 0,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_d},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_light, .dstBinding = 1,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_light, .dstBinding = 2,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_a},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_light, .dstBinding = 3,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_m},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_light, .dstBinding = 4,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_l},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_light, .dstBinding = 5,
             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii_o},
         };
         vkUpdateDescriptorSets(vk->dev, 6, wr, 0, NULL);

         if (st->chained) {
            VkDescriptorSetAllocateInfo saic = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .descriptorPool = st->dpool, .descriptorSetCount = 1, .pSetLayouts = &st->dsl_classify};
            GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &saic, &out->set_classify));
            VkWriteDescriptorSet wrc[2] = {
               {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_classify, .dstBinding = 0,
                .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_l},
               {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set_classify, .dstBinding = 1,
                .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_m},
            };
            vkUpdateDescriptorSets(vk->dev, 2, wrc, 0, NULL);
         }
      }
   }
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   VkClearColorValue poison = {.float32 = {1e6f, 1e6f, 1e6f, 1e6f}};
   VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   for (int i = 0; i < count; i++) {
      VkImage img = st->outputs[i].hdr.img;
      gb_img_barrier(cb, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
      vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &poison, 1, &range);
      gb_img_barrier(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      if (st->chained) {
         vkCmdFillBuffer(cb, st->outputs[i].tile_masks.buf, 0, mask_bytes, 0xdeadbeefu);
         cp_mem_barrier(cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      }
   }
   gb_oneshot_end(vk, cb);
}

static void
cp_light_teardown(struct gb_vk *vk, void *p)
{
   struct cp_light_state *st = p;
   if (st->pipe_classify) vkDestroyPipeline(vk->dev, st->pipe_classify, NULL);
   if (st->layout_classify) vkDestroyPipelineLayout(vk->dev, st->layout_classify, NULL);
   if (st->dsl_classify) vkDestroyDescriptorSetLayout(vk->dev, st->dsl_classify, NULL);
   vkDestroyPipeline(vk->dev, st->pipe_light, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout_light, NULL);
   cp_light_free_outputs(vk, st);
   vkDestroyDescriptorSetLayout(vk->dev, st->dsl_light, NULL);
   vkDestroySampler(vk->dev, st->smp, NULL);
   gb_buf_destroy(vk, &st->lights_buf);
   gb_img_destroy(vk, &st->albedo_tex);
   gb_img_destroy(vk, &st->norm_tex);
   gb_img_destroy(vk, &st->depth_tex);
   free(st->depth_cpu);
   free(st->norm_cpu);
   free(st->albedo_cpu);
   free(st->masks_cpu);
   free(st);
}

static void
cp_light_record(void *p, VkCommandBuffer cb, int output)
{
   struct cp_light_state *st = p;
   struct cp_light_output *out = &st->outputs[output];
   if (st->chained) {
      uint32_t cpc[4] = {st->tx, st->ty, GB_CP_LIGHT_COUNT, CP_LIGHT_SEED};
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_classify);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->layout_classify, 0, 1, &out->set_classify, 0, NULL);
      vkCmdPushConstants(cb, st->layout_classify, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), cpc);
      vkCmdDispatch(cb, (st->tx * st->ty + 63u) / 64u, 1, 1);
      /* Pure SSBO COMPUTE->COMPUTE dependency (weak CDM ordering target). */
      cp_mem_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
   }
   uint32_t lpc[4] = {st->w, st->h, st->steps, CP_LIGHT_SEED};
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe_light);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->layout_light, 0, 1, &out->set_light, 0, NULL);
   vkCmdPushConstants(cb, st->layout_light, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lpc), lpc);
   vkCmdDispatch(cb, st->tx, st->ty, 1);
}

static void
cp_light_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 2560, h = 1600;
   parse_cp_res(gb_param(o, "res", "t2"), &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
cp_light_check(struct gb_vk *vk, void *p, int output, struct gb_check *chk)
{
   struct cp_light_state *st = p;
   size_t bytes = (size_t)st->w * st->h * 8u;
   uint16_t *got = malloc(bytes);
   if (!got) gb_die("tiled_lighting readback alloc failed");
   gb_img_readback(vk, &st->outputs[output].hdr, VK_IMAGE_LAYOUT_GENERAL, got, 8u);
   gb_cp_light_check(chk, got, st->w, st->h, st->steps, CP_LIGHT_SEED,
                     st->depth_cpu, st->norm_cpu, st->albedo_cpu, st->lights_cpu, st->masks_cpu);
   free(got);
}

static const char *const cp_light_params[] = {"res", "steps", "mode", NULL};
static const struct gb_stream_test t_compute_tiled_lighting = {
   .name = "compute.tiled_lighting",
   .known_params = cp_light_params,
   .default_depths = {1, 4}, .ndefault = 2,
   .setup = cp_light_setup,
   .teardown = cp_light_teardown,
   .reset_outputs = cp_light_reset,
   .record_output = cp_light_record,
   .derive = cp_light_derive,
   .check_output = cp_light_check,
};

int gb_run_compute_tiled_lighting(const struct gb_opts *o)
{
   return gb_run_stream_test(o, &t_compute_tiled_lighting);
}

/* ==================== 3. render.gbuf_opaque ==================== */

struct cp_gbuf_state {
   uint32_t w, h, passes, draws;
   uint64_t last_k;
   struct gb_img rt[4], depth;
   struct gb_img norm_tex, rough_tex, albedo_tex;
   VkSampler smp;
   VkDescriptorSetLayout dsl;
   VkDescriptorPool dpool;
   VkDescriptorSet set;
   VkPipelineLayout layout;
   VkPipeline pipe;
   uint8_t *norm_cpu, *rough_cpu, *albedo_cpu;
};

static void *
cp_gbuf_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "1080p");
   long passes = gb_param_int(o, "passes", 6);
   long draws = gb_param_int(o, "draws", 240);
   uint32_t w = 0, h = 0;
   if (!parse_cp_res(res_s, &w, &h) || !strcmp(res_s, "small") || !strcmp(res_s, "2048")) {
      snprintf(err, n, "bad res %s (t2|1080p|half)", res_s);
      return NULL;
   }
   if (passes < 1 || passes > 16) {
      snprintf(err, n, "passes must be 1..16");
      return NULL;
   }
   if (draws < passes || draws > 1200) {
      snprintf(err, n, "draws must be passes..1200");
      return NULL;
   }
   struct cp_gbuf_state *st = calloc(1, sizeof(*st));
   st->w = w; st->h = h; st->passes = (uint32_t)passes; st->draws = (uint32_t)draws;
   st->norm_cpu = malloc(64u * 64u * 4u);
   st->rough_cpu = malloc(64u * 64u * 4u);
   st->albedo_cpu = malloc(64u * 64u * 4u);
   gb_cp_gbuf_fill_inputs(st->norm_cpu, st->rough_cpu, st->albedo_cpu);

   const VkFormat fmts[4] = {
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R16G16_SFLOAT,
   };
   for (int i = 0; i < 4; i++) {
      VkImageUsageFlags u = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      gb_img_create(vk, w, h, fmts[i], u, &st->rt[i]);
   }
   gb_img_create_ex(vk, w, h, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &st->depth);

   VkCommandBuffer init_cb = gb_oneshot_begin(vk);
   for (int i = 0; i < 4; i++)
      gb_img_barrier(init_cb, st->rt[i].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkImageMemoryBarrier2 db = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
      .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = st->depth.img,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo ddi = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                           .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &db};
   vkCmdPipelineBarrier2(init_cb, &ddi);
   gb_oneshot_end(vk, init_cb);

   gb_img_create(vk, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->norm_tex);
   cp_upload_img2d(vk, &st->norm_tex, st->norm_cpu, 4u,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   gb_img_create(vk, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->rough_tex);
   cp_upload_img2d(vk, &st->rough_tex, st->rough_cpu, 4u,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   gb_img_create(vk, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->albedo_tex);
   cp_upload_img2d(vk, &st->albedo_tex, st->albedo_cpu, 4u,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   st->smp = cp_make_sampler(vk, VK_SAMPLER_ADDRESS_MODE_REPEAT);

   VkDescriptorSetLayoutBinding bs[3];
   for (uint32_t i = 0; i < 3; i++)
      bs[i] = (VkDescriptorSetLayoutBinding){
         .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT};
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = bs};
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->dsl));

   VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
   GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &dpci, NULL, &st->dpool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = st->dpool, .descriptorSetCount = 1, .pSetLayouts = &st->dsl};
   GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &dsai, &st->set));
   VkDescriptorImageInfo iis[3] = {
      {st->smp, st->norm_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {st->smp, st->rough_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {st->smp, st->albedo_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
   };
   VkWriteDescriptorSet wr[3];
   for (uint32_t i = 0; i < 3; i++)
      wr[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = st->set, .dstBinding = i,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &iis[i]};
   vkUpdateDescriptorSets(vk->dev, 3, wr, 0, NULL);

   VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
   VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &st->dsl,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout));

   VkShaderModule vs = gb_shader(vk, GB_SPV(cp_gbuf_vert));
   VkShaderModule fs = gb_shader(vk, GB_SPV(cp_gbuf_frag));
   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL};
   VkPipelineColorBlendAttachmentState cba[4];
   for (int i = 0; i < 4; i++)
      cba[i] = (VkPipelineColorBlendAttachmentState){.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cbs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 4, .pAttachments = cba};
   VkDynamicState dyn_s[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn_s};
   VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 4, .pColorAttachmentFormats = fmts,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT};
   VkGraphicsPipelineCreateInfo gci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp,
      .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
      .pColorBlendState = &cbs, .pDynamicState = &dyn, .layout = st->layout};
   GB_VK_CHECK(vkCreateGraphicsPipelines(vk->dev, VK_NULL_HANDLE, 1, &gci, NULL, &st->pipe));
   vkDestroyShaderModule(vk->dev, vs, NULL);
   vkDestroyShaderModule(vk->dev, fs, NULL);
   return st;
}

static void
cp_gbuf_teardown(struct gb_vk *vk, void *p)
{
   struct cp_gbuf_state *st = p;
   vkDestroyPipeline(vk->dev, st->pipe, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout, NULL);
   vkDestroyDescriptorPool(vk->dev, st->dpool, NULL);
   vkDestroyDescriptorSetLayout(vk->dev, st->dsl, NULL);
   vkDestroySampler(vk->dev, st->smp, NULL);
   gb_img_destroy(vk, &st->albedo_tex);
   gb_img_destroy(vk, &st->rough_tex);
   gb_img_destroy(vk, &st->norm_tex);
   gb_img_destroy(vk, &st->depth);
   for (int i = 0; i < 4; i++) gb_img_destroy(vk, &st->rt[i]);
   free(st->norm_cpu);
   free(st->rough_cpu);
   free(st->albedo_cpu);
   free(st);
}

static void
cp_gbuf_record(void *p, VkCommandBuffer cb, uint64_t k)
{
   struct cp_gbuf_state *st = p;
   st->last_k = k;
   uint32_t seed = (uint32_t)(k & 15u);
   VkViewport vp = {0, 0, (float)st->w, (float)st->h, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {st->w, st->h}};

   for (uint32_t pass = 0; pass < st->passes; pass++) {
      cp_mem_barrier(cb,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

      VkRenderingAttachmentInfo catts[4];
      for (int i = 0; i < 4; i++) {
         catts[i] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = st->rt[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = pass == 0 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
      }
      VkRenderingAttachmentInfo datt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = st->depth.view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = pass == 0 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.depthStencil = {1.0f, 0}},
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {st->w, st->h}},
         .layerCount = 1,
         .colorAttachmentCount = 4, .pColorAttachments = catts,
         .pDepthAttachment = &datt};
      vkCmdBeginRendering(cb, &ri);
      vkCmdSetViewport(cb, 0, 1, &vp);
      vkCmdSetScissor(cb, 0, 1, &sc);
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->layout, 0, 1, &st->set, 0, NULL);

      uint32_t d0 = (pass * st->draws) / st->passes;
      uint32_t d1 = ((pass + 1u) * st->draws) / st->passes;
      for (uint32_t d = d0; d < d1; d++) {
         uint32_t pc[4] = {d, (d + seed) & 3u, seed, 0u};
         vkCmdPushConstants(cb, st->layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                            0, sizeof(pc), pc);
         vkCmdDraw(cb, 6, 1, 0, 0);
      }
      vkCmdEndRendering(cb);
   }
}

static void
cp_gbuf_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 1920, h = 1080;
   parse_cp_res(gb_param(o, "res", "1080p"), &w, &h);
   long passes = gb_param_int(o, "passes", 6);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_gbuf_check(struct gb_vk *vk, void *p, struct gb_check *chk)
{
   struct cp_gbuf_state *st = p;
   size_t npix = (size_t)st->w * st->h;
   uint8_t *rt2 = malloc(npix * 4u);
   uint16_t *rt3 = malloc(npix * 4u);
   if (!rt2 || !rt3) gb_die("gbuf_opaque readback alloc failed");
   gb_img_readback(vk, &st->rt[2], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt2, 4u);
   gb_img_readback(vk, &st->rt[3], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt3, 4u);
   gb_cp_gbuf_check(chk, rt2, rt3, st->w, st->h, st->draws, (uint32_t)(st->last_k & 15u),
                    st->norm_cpu, st->rough_cpu, st->albedo_cpu);
   free(rt2);
   free(rt3);
}

static const char *const cp_gbuf_params[] = {"res", "passes", "draws", NULL};
static const struct gb_stream_test t_render_gbuf_opaque = {
   .name = "render.gbuf_opaque",
   .known_params = cp_gbuf_params,
   .default_depths = {1, 2}, .ndefault = 2,
   .single_queue = true,
   .setup = cp_gbuf_setup,
   .teardown = cp_gbuf_teardown,
   .record = cp_gbuf_record,
   .derive = cp_gbuf_derive,
   .check = cp_gbuf_check,
};

int gb_run_render_gbuf_opaque(const struct gb_opts *o)
{
   if (o->mode == GB_MODE_QUEUES) {
      const int *depths = o->ndepths ? o->depths : t_render_gbuf_opaque.default_depths;
      int nd = o->ndepths ? o->ndepths : t_render_gbuf_opaque.ndefault;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "mode=queues would share writable G-buffer");
      return 0;
   }
   return gb_run_stream_test(o, &t_render_gbuf_opaque);
}

/* ==================== 4. render.depth_clear_load ==================== */

enum cp_depth_mode { CP_DMODE_SAME_CB = 0, CP_DMODE_MULTI_CB, CP_DMODE_CLEAR_OP };

struct cp_depth_state {
   uint32_t w, h, passes;
   enum cp_depth_mode mode;
   bool is_d16;
   VkFormat dfmt;
   uint64_t last_k;
   struct gb_img depth[12];
   VkPipelineLayout layout;
   VkPipeline pipe;
};

static VkPipeline
cp_make_depth_pipe(struct gb_vk *vk, VkPipelineLayout layout, VkFormat dfmt)
{
   VkShaderModule vs = gb_shader(vk, GB_SPV(cp_depth_vert));
   VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"};
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS};
   VkPipelineColorBlendStateCreateInfo cbs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
   VkDynamicState dyn_s[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn_s};
   VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .depthAttachmentFormat = dfmt};
   VkGraphicsPipelineCreateInfo gci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
      .stageCount = 1, .pStages = &stage,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp,
      .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
      .pColorBlendState = &cbs, .pDynamicState = &dyn, .layout = layout};
   VkPipeline pipe = VK_NULL_HANDLE;
   GB_VK_CHECK(vkCreateGraphicsPipelines(vk->dev, VK_NULL_HANDLE, 1, &gci, NULL, &pipe));
   vkDestroyShaderModule(vk->dev, vs, NULL);
   return pipe;
}

static bool
cp_depth_parse(const struct gb_opts *o, uint32_t *w, uint32_t *h, uint32_t *passes,
               bool *is_d16, enum cp_depth_mode *mode, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "2048");
   const char *fmt_s = gb_param(o, "fmt", "d32f");
   const char *mode_s = gb_param(o, "mode", "same_cb");
   long p = gb_param_int(o, "passes", 6);
   if (!parse_cp_res(res_s, w, h) || !strcmp(res_s, "small") || !strcmp(res_s, "half")) {
      snprintf(err, n, "bad res %s (t2|1080p|2048)", res_s);
      return false;
   }
   if (!strcmp(fmt_s, "d32f")) *is_d16 = false;
   else if (!strcmp(fmt_s, "d16")) *is_d16 = true;
   else {
      snprintf(err, n, "fmt must be d32f or d16");
      return false;
   }
   if (!strcmp(mode_s, "same_cb")) *mode = CP_DMODE_SAME_CB;
   else if (!strcmp(mode_s, "multi_cb")) *mode = CP_DMODE_MULTI_CB;
   else if (!strcmp(mode_s, "clear_op")) *mode = CP_DMODE_CLEAR_OP;
   else {
      snprintf(err, n, "mode must be same_cb, multi_cb or clear_op");
      return false;
   }
   if (p < 1 || p > 12) {
      snprintf(err, n, "passes must be 1..12");
      return false;
   }
   *passes = (uint32_t)p;
   return true;
}

static void
cp_depth_init_images(struct gb_vk *vk, struct cp_depth_state *st)
{
   st->dfmt = st->is_d16 ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT;
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   for (uint32_t i = 0; i < st->passes; i++) {
      gb_img_create_ex(vk, st->w, st->h, st->dfmt, VK_SAMPLE_COUNT_1_BIT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       VK_IMAGE_ASPECT_DEPTH_BIT, &st->depth[i]);
      VkImageMemoryBarrier2 b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = st->depth[i].img,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      };
      VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                             .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
      vkCmdPipelineBarrier2(cb, &di);
   }
   gb_oneshot_end(vk, cb);
   VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float)};
   VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout));
   st->pipe = cp_make_depth_pipe(vk, st->layout, st->dfmt);
}

static void
cp_depth_destroy_images(struct gb_vk *vk, struct cp_depth_state *st)
{
   vkDestroyPipeline(vk->dev, st->pipe, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout, NULL);
   for (uint32_t i = 0; i < st->passes; i++)
      gb_img_destroy(vk, &st->depth[i]);
}

static void
cp_depth_record_clear_pass(VkCommandBuffer cb, const struct gb_img *im, uint32_t w, uint32_t h)
{
   VkRenderingAttachmentInfo datt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = im->view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = {.depthStencil = {1.0f, 0}},
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}}, .layerCount = 1, .pDepthAttachment = &datt};
   vkCmdBeginRendering(cb, &ri);
   vkCmdEndRendering(cb);
}

static void
cp_depth_record_draw_pass(VkCommandBuffer cb, const struct cp_depth_state *st, const struct gb_img *im,
                          VkAttachmentLoadOp load_op, float quad_z)
{
   VkViewport vp = {0, 0, (float)st->w, (float)st->h, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {st->w, st->h}};
   VkRenderingAttachmentInfo datt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = im->view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = {.depthStencil = {1.0f, 0}},
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {st->w, st->h}}, .layerCount = 1, .pDepthAttachment = &datt};
   vkCmdBeginRendering(cb, &ri);
   vkCmdSetViewport(cb, 0, 1, &vp);
   vkCmdSetScissor(cb, 0, 1, &sc);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->pipe);
   vkCmdPushConstants(cb, st->layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &quad_z);
   vkCmdDraw(cb, 6, 1, 0, 0);
   vkCmdEndRendering(cb);
}

static void
cp_depth_verify_final(struct gb_vk *vk, const struct cp_depth_state *st, float quad_z, struct gb_check *chk)
{
   const struct gb_img *target = &st->depth[st->passes - 1u];
   size_t npix = (size_t)st->w * st->h;
   if (st->is_d16) {
      uint16_t *got = malloc(npix * sizeof(uint16_t));
      if (!got) gb_die("depth_clear_load readback alloc failed");
      cp_depth_readback(vk, target, got, sizeof(uint16_t));
      gb_cp_depth_check_d16(chk, got, st->w, st->h, quad_z, 1.0f);
      free(got);
   } else {
      float *got = malloc(npix * sizeof(float));
      if (!got) gb_die("depth_clear_load readback alloc failed");
      cp_depth_readback(vk, target, got, sizeof(float));
      gb_cp_depth_check_d32f(chk, got, st->w, st->h, quad_z, 1.0f);
      free(got);
   }
}

static void *
cp_depth_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   struct cp_depth_state *st = calloc(1, sizeof(*st));
   if (!cp_depth_parse(o, &st->w, &st->h, &st->passes, &st->is_d16, &st->mode, err, n)) {
      free(st);
      return NULL;
   }
   cp_depth_init_images(vk, st);
   return st;
}

static void
cp_depth_teardown(struct gb_vk *vk, void *p)
{
   struct cp_depth_state *st = p;
   cp_depth_destroy_images(vk, st);
   free(st);
}

static void
cp_depth_record(void *p, VkCommandBuffer cb, uint64_t k)
{
   struct cp_depth_state *st = p;
   st->last_k = k;
   float quad_z = 0.25f + 0.0625f * (float)(k & 3u);
   /* Order reuse of shared depth images across back-to-back submissions. */
   cp_mem_barrier(cb,
                  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
   for (uint32_t i = 0; i < st->passes; i++) {
      if (st->mode == CP_DMODE_CLEAR_OP) {
         cp_depth_record_draw_pass(cb, st, &st->depth[i], VK_ATTACHMENT_LOAD_OP_CLEAR, quad_z);
      } else {
         cp_depth_record_clear_pass(cb, &st->depth[i], st->w, st->h);
         cp_mem_barrier(cb,
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
         cp_depth_record_draw_pass(cb, st, &st->depth[i], VK_ATTACHMENT_LOAD_OP_LOAD, quad_z);
      }
   }
}

static void
cp_depth_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 6);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_depth_check(struct gb_vk *vk, void *p, struct gb_check *chk)
{
   struct cp_depth_state *st = p;
   float quad_z = 0.25f + 0.0625f * (float)(st->last_k & 3u);
   cp_depth_verify_final(vk, st, quad_z, chk);
}

static const char *const cp_depth_params[] = {"fmt", "res", "mode", "passes", NULL};
static const struct gb_stream_test t_render_depth_clear_load = {
   .name = "render.depth_clear_load",
   .known_params = cp_depth_params,
   .default_depths = {1, 2}, .ndefault = 2,
   .single_queue = true,
   .setup = cp_depth_setup,
   .teardown = cp_depth_teardown,
   .record = cp_depth_record,
   .derive = cp_depth_derive,
   .check = cp_depth_check,
};

static int
run_depth_multi_cb(const struct gb_opts *o)
{
   struct cp_depth_state st = {0};
   char err[128] = "";
   if (!cp_depth_parse(o, &st.w, &st.h, &st.passes, &st.is_d16, &st.mode, err, sizeof(err))) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", err);
      return 0;
   }
   const int def_depths[2] = {1, 2};
   const int *depths = o->ndepths ? o->depths : def_depths;
   int nd = o->ndepths ? o->ndepths : 2;
   if (o->mode != GB_MODE_QUEUE) {
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip",
                          "render.depth_clear_load mode=multi_cb supports mode=queue only");
      return 0;
   }
   struct gb_vk vk;
   if (gb_vk_create(&vk, o->device, 1) != 0) {
      gb_result_simple(o, o->mode, 1, NULL, "skip", "device init failed");
      return 0;
   }
   cp_depth_init_images(&vk, &st);
   uint32_t ncbs = st.passes * 2u;
   uint64_t W = (uint64_t)o->warmup_ms * 1000000ull;
   uint64_t R = (uint64_t)o->run_ms * 1000000ull;

   for (int di = 0; di < nd; di++) {
      int depth = depths[di];
      if (depth < 1 || depth > 8) {
         gb_result_simple(o, o->mode, depth, NULL, "skip", "depth must be 1..8");
         continue;
      }
      VkCommandPool pools[8];
      VkCommandBuffer cbs[8 * 24];
      VkSemaphore tl;
      VkSemaphoreTypeCreateInfo stci = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0};
      VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &stci};
      GB_VK_CHECK(vkCreateSemaphore(vk.dev, &sci, NULL, &tl));
      for (int s = 0; s < depth; s++) {
         VkCommandPoolCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = vk.qfam};
         GB_VK_CHECK(vkCreateCommandPool(vk.dev, &cpci, NULL, &pools[s]));
         VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pools[s], .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = ncbs};
         GB_VK_CHECK(vkAllocateCommandBuffers(vk.dev, &cbai, &cbs[(size_t)s * ncbs]));
      }

      struct gb_pass pass = {.nwin = o->runs, .win_s = (double)R / 1e9};
      uint64_t t0 = gb_now_ns(), tm0 = t0 + W, t_end = tm0 + (uint64_t)o->runs * R;
      uint64_t slot_val[8] = {0}, slot_sub_ns[8] = {0};
      uint64_t k = 0;

      for (;;) {
         int s = (int)(k % (uint64_t)depth);
         if (slot_val[s] > 0) {
            VkSemaphoreWaitInfo wi = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
               .semaphoreCount = 1, .pSemaphores = &tl, .pValues = &slot_val[s]};
            GB_VK_CHECK(vkWaitSemaphores(vk.dev, &wi, 10ull * 1000000000ull));
            uint64_t done_ns = gb_now_ns();
            if (done_ns >= tm0 && done_ns < t_end) {
               int widx = (int)((done_ns - tm0) / R);
               if (widx >= 0 && widx < pass.nwin) pass.win_count[widx]++;
               gb_samples_push(&pass.latency, (double)(done_ns - slot_sub_ns[s]) / 1e3);
               pass.submits++;
            }
            if (done_ns >= t_end) break;
         }

         float quad_z = 0.25f + 0.0625f * (float)(k & 3u);
         uint64_t tr0 = gb_now_ns();
         GB_VK_CHECK(vkResetCommandPool(vk.dev, pools[s], 0));
         VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
         VkCommandBufferSubmitInfo cbsis[24];
         for (uint32_t i = 0; i < st.passes; i++) {
            VkCommandBuffer cb_clr = cbs[(size_t)s * ncbs + i * 2u];
            VkCommandBuffer cb_drw = cbs[(size_t)s * ncbs + i * 2u + 1u];
            GB_VK_CHECK(vkBeginCommandBuffer(cb_clr, &bi));
            if (i == 0)
               cp_mem_barrier(cb_clr,
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            cp_depth_record_clear_pass(cb_clr, &st.depth[i], st.w, st.h);
            GB_VK_CHECK(vkEndCommandBuffer(cb_clr));

            GB_VK_CHECK(vkBeginCommandBuffer(cb_drw, &bi));
            cp_mem_barrier(cb_drw,
                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            cp_depth_record_draw_pass(cb_drw, &st, &st.depth[i], VK_ATTACHMENT_LOAD_OP_LOAD, quad_z);
            GB_VK_CHECK(vkEndCommandBuffer(cb_drw));

            cbsis[i * 2u] = (VkCommandBufferSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb_clr};
            cbsis[i * 2u + 1u] = (VkCommandBufferSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb_drw};
         }
         uint64_t tr1 = gb_now_ns();
         uint64_t sig_v = ++k;
         VkSemaphoreSubmitInfo sinfo = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = tl, .value = sig_v, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
         VkSubmitInfo2 si2 = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = ncbs, .pCommandBufferInfos = cbsis,
            .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &sinfo};
         GB_VK_CHECK(vkQueueSubmit2(vk.queues[0], 1, &si2, VK_NULL_HANDLE));
         uint64_t ts1 = gb_now_ns();
         slot_val[s] = sig_v;
         slot_sub_ns[s] = tr1;
         if (ts1 >= tm0 && ts1 < t_end) {
            gb_samples_push(&pass.record_cpu, (double)(tr1 - tr0) / 1e3);
            gb_samples_push(&pass.submit_cpu, (double)(ts1 - tr1) / 1e3);
         }
      }
      for (int s = 0; s < depth; s++) {
         if (slot_val[s] > 0) {
            VkSemaphoreWaitInfo wi = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
               .semaphoreCount = 1, .pSemaphores = &tl, .pValues = &slot_val[s]};
            GB_VK_CHECK(vkWaitSemaphores(vk.dev, &wi, 10ull * 1000000000ull));
         }
         vkDestroyCommandPool(vk.dev, pools[s], NULL);
      }
      vkDestroySemaphore(vk.dev, tl, NULL);

      struct gb_result res;
      gb_result_begin(&res, o, GB_MODE_QUEUE, depth, NULL);
      gb_result_run_info(&res, o->warmup_ms, o->runs, o->run_ms);
      bool complete = true;
      for (int i = 0; i < pass.nwin; i++) complete &= pass.win_count[i] > 0;
      if (!complete) {
         gb_result_finish(&res, "fail", NULL, "one or more measured windows had no completions");
      } else {
         gb_result_stream_metrics(&res, &pass, NULL);
         struct gb_samples us = {0};
         gb_pass_rate(&pass, &us);
         cp_depth_derive(o, &res, &us);
         gb_samples_free(&us);
         gb_result_end_metrics(&res);
         struct gb_check chk = {0};
         float last_z = 0.25f + 0.0625f * (float)((k - 1u) & 3u);
         cp_depth_verify_final(&vk, &st, last_z, &chk);
         gb_result_check(&res, &chk);
         gb_result_finish(&res, chk.valid ? "ok" : "fail", "us_per_submit",
                          chk.valid ? NULL : "depth readback mismatch");
      }
      gb_pass_free(&pass);
   }

   cp_depth_destroy_images(&vk, &st);
   gb_vk_destroy(&vk);
   return 0;
}

int
gb_run_render_depth_clear_load(const struct gb_opts *o)
{
   if (!gb_check_params(o, cp_depth_params)) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "unknown param");
      return 0;
   }
   if (!strcmp(gb_param(o, "mode", "same_cb"), "multi_cb"))
      return run_depth_multi_cb(o);
   if (o->mode == GB_MODE_QUEUES) {
      const int *depths = o->ndepths ? o->depths : t_render_depth_clear_load.default_depths;
      int nd = o->ndepths ? o->ndepths : t_render_depth_clear_load.ndefault;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "mode=queues would share writable depth targets");
      return 0;
   }
   return gb_run_stream_test(o, &t_render_depth_clear_load);
}

/* ==================== 5. render.disjoint_att_barriers ==================== */

enum cp_disjoint_kind { CP_DJ_DISJOINT = 0, CP_DJ_UAB, CP_DJ_CDM_FEED };

struct cp_disjoint_state {
   enum cp_disjoint_kind kind;
   uint32_t w, h, passes;
   uint64_t last_k;
   struct gb_img rts[32];
   struct gb_pipe gfx_plain;
   /* UAB mode resources */
   struct gb_img uab_tex[4];
   VkSampler uab_smp;
   VkDescriptorSetLayout uab_dsl;
   VkDescriptorPool uab_dpool;
   VkDescriptorSet uab_set;
   VkPipelineLayout uab_layout;
   VkPipeline uab_pipe;
   /* CDM-feed mode resources */
   struct gb_buf feed_buf;
   struct gb_pipe cdm_pipe;
   VkDescriptorSetLayout cdm_gfx_dsl;
   VkDescriptorPool cdm_gfx_dpool;
   VkDescriptorSet cdm_gfx_set;
   VkPipelineLayout cdm_gfx_layout;
   VkPipeline cdm_gfx_pipe;
};

static VkPipeline
cp_make_color_pipe(struct gb_vk *vk, const uint32_t *fs_code, size_t fs_bytes, VkPipelineLayout layout)
{
   VkShaderModule vs = gb_shader(vk, GB_SPV(fs_vert));
   VkShaderModule fs = gb_shader(vk, fs_code, fs_bytes);
   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cbs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
   VkDynamicState dyn_s[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn_s};
   VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
   VkGraphicsPipelineCreateInfo gci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp,
      .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cbs,
      .pDynamicState = &dyn, .layout = layout};
   VkPipeline pipe = VK_NULL_HANDLE;
   GB_VK_CHECK(vkCreateGraphicsPipelines(vk->dev, VK_NULL_HANDLE, 1, &gci, NULL, &pipe));
   vkDestroyShaderModule(vk->dev, vs, NULL);
   vkDestroyShaderModule(vk->dev, fs, NULL);
   return pipe;
}

static void *
cp_disjoint_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *kind_s = gb_param(o, "kind", "disjoint");
   const char *res_s = gb_param(o, "res", "small");
   long passes = gb_param_int(o, "passes", 24);
   enum cp_disjoint_kind kind;
   if (!strcmp(kind_s, "disjoint")) kind = CP_DJ_DISJOINT;
   else if (!strcmp(kind_s, "disjoint_uab")) kind = CP_DJ_UAB;
   else if (!strcmp(kind_s, "cdm_feed")) kind = CP_DJ_CDM_FEED;
   else {
      snprintf(err, n, "kind must be disjoint, disjoint_uab or cdm_feed");
      return NULL;
   }
   if (kind == CP_DJ_UAB && !vk->has_uab_sampled_images) {
      snprintf(err, n, "device lacks descriptorBindingSampledImageUpdateAfterBind");
      return NULL;
   }
   uint32_t w = 0, h = 0;
   if (!parse_cp_res(res_s, &w, &h) || (!strcmp(res_s, "t2")) || (!strcmp(res_s, "2048")) || (!strcmp(res_s, "1080p"))) {
      snprintf(err, n, "bad res %s (small|half)", res_s);
      return NULL;
   }
   if (passes < 4 || passes > 32) {
      snprintf(err, n, "passes must be 4..32");
      return NULL;
   }
   struct cp_disjoint_state *st = calloc(1, sizeof(*st));
   st->kind = kind; st->w = w; st->h = h; st->passes = (uint32_t)passes;

   VkCommandBuffer init_cb = gb_oneshot_begin(vk);
   for (uint32_t i = 0; i < st->passes; i++) {
      gb_img_create(vk, w, h, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &st->rts[i]);
      gb_img_barrier(init_cb, st->rts[i].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   }
   gb_oneshot_end(vk, init_cb);

   if (kind == CP_DJ_DISJOINT) {
      gb_graphics_pipe(vk, GB_SPV(fs_vert), GB_SPV(color_frag),
                       VK_FORMAT_R8G8B8A8_UNORM, GB_BLEND_NONE, 16, &st->gfx_plain);
   } else if (kind == CP_DJ_UAB) {
      st->uab_smp = cp_make_sampler(vk, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
      for (uint32_t s = 0; s < 4u; s++) {
         uint8_t px[4], img_data[4 * 4 * 4];
         gb_cp_disjoint_uab_texel(s, px);
         for (int j = 0; j < 16; j++) memcpy(img_data + j * 4, px, 4);
         gb_img_create(vk, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->uab_tex[s]);
         cp_upload_img2d(vk, &st->uab_tex[s], img_data, 4u,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
      }
      VkDescriptorBindingFlags bf =
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
      VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1, .pBindingFlags = &bf};
      VkDescriptorSetLayoutBinding b0 = {
         .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 16, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT};
      VkDescriptorSetLayoutCreateInfo dci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bfci,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         .bindingCount = 1, .pBindings = &b0};
      GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->uab_dsl));

      VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16};
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &dpci, NULL, &st->uab_dpool));
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = st->uab_dpool, .descriptorSetCount = 1, .pSetLayouts = &st->uab_dsl};
      GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &dsai, &st->uab_set));
      VkDescriptorImageInfo iis[4];
      for (uint32_t s = 0; s < 4u; s++)
         iis[s] = (VkDescriptorImageInfo){st->uab_smp, st->uab_tex[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkWriteDescriptorSet wr = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = st->uab_set, .dstBinding = 0,
         .dstArrayElement = 0, .descriptorCount = 4,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = iis};
      vkUpdateDescriptorSets(vk->dev, 1, &wr, 0, NULL);

      VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20};
      VkPipelineLayoutCreateInfo lci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1, .pSetLayouts = &st->uab_dsl,
         .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
      GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->uab_layout));
      st->uab_pipe = cp_make_color_pipe(vk, GB_SPV(cp_disjoint_uab_frag), st->uab_layout);
   } else {
      gb_buf_create(vk, 32u * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, &st->feed_buf);
      gb_compute_pipe(vk, GB_SPV(cp_disjoint_cdm_comp), 1, 8, &st->cdm_pipe);
      struct gb_buf *bs[1] = {&st->feed_buf};
      gb_pipe_set_buffers(vk, &st->cdm_pipe, bs, 1);

      VkDescriptorSetLayoutBinding b0 = {
         .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT};
      VkDescriptorSetLayoutCreateInfo dci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b0};
      GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->cdm_gfx_dsl));
      VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &dpci, NULL, &st->cdm_gfx_dpool));
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = st->cdm_gfx_dpool, .descriptorSetCount = 1, .pSetLayouts = &st->cdm_gfx_dsl};
      GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &dsai, &st->cdm_gfx_set));
      VkDescriptorBufferInfo dbi = {st->feed_buf.buf, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet wr = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = st->cdm_gfx_set, .dstBinding = 0,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi};
      vkUpdateDescriptorSets(vk->dev, 1, &wr, 0, NULL);

      VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
      VkPipelineLayoutCreateInfo lci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1, .pSetLayouts = &st->cdm_gfx_dsl,
         .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
      GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->cdm_gfx_layout));
      st->cdm_gfx_pipe = cp_make_color_pipe(vk, GB_SPV(cp_disjoint_cdm_frag), st->cdm_gfx_layout);
   }
   return st;
}

static void
cp_disjoint_teardown(struct gb_vk *vk, void *p)
{
   struct cp_disjoint_state *st = p;
   if (st->kind == CP_DJ_DISJOINT) {
      gb_pipe_destroy(vk, &st->gfx_plain);
   } else if (st->kind == CP_DJ_UAB) {
      vkDestroyPipeline(vk->dev, st->uab_pipe, NULL);
      vkDestroyPipelineLayout(vk->dev, st->uab_layout, NULL);
      vkDestroyDescriptorPool(vk->dev, st->uab_dpool, NULL);
      vkDestroyDescriptorSetLayout(vk->dev, st->uab_dsl, NULL);
      vkDestroySampler(vk->dev, st->uab_smp, NULL);
      for (int s = 0; s < 4; s++) gb_img_destroy(vk, &st->uab_tex[s]);
   } else {
      vkDestroyPipeline(vk->dev, st->cdm_gfx_pipe, NULL);
      vkDestroyPipelineLayout(vk->dev, st->cdm_gfx_layout, NULL);
      vkDestroyDescriptorPool(vk->dev, st->cdm_gfx_dpool, NULL);
      vkDestroyDescriptorSetLayout(vk->dev, st->cdm_gfx_dsl, NULL);
      gb_pipe_destroy(vk, &st->cdm_pipe);
      gb_buf_destroy(vk, &st->feed_buf);
   }
   for (uint32_t i = 0; i < st->passes; i++) gb_img_destroy(vk, &st->rts[i]);
   free(st);
}

static void
cp_disjoint_record(void *p, VkCommandBuffer cb, uint64_t k)
{
   struct cp_disjoint_state *st = p;
   st->last_k = k;
   uint32_t seed = (uint32_t)(k & 31u);
   VkViewport vp = {0, 0, (float)st->w, (float)st->h, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {st->w, st->h}};

   if (st->kind == CP_DJ_CDM_FEED) {
      /* Ensure previous submission's fragment reads finish before CDM overwrites feed_buf. */
      cp_mem_barrier(cb, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   } else {
      cp_mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   }

   for (uint32_t i = 0; i < st->passes; i++) {
      if (i > 0) {
         /* Global COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT barrier (vkd3d pattern). */
         cp_mem_barrier(cb,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      }
      if (st->kind == CP_DJ_CDM_FEED) {
         uint32_t cpc[2] = {i, seed};
         vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->cdm_pipe.pipe);
         vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->cdm_pipe.layout, 0, 1, &st->cdm_pipe.set, 0, NULL);
         vkCmdPushConstants(cb, st->cdm_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), cpc);
         vkCmdDispatch(cb, 1, 1, 1);
         cp_mem_barrier(cb,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
      }
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = st->rts[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {st->w, st->h}},
         .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &att};
      vkCmdBeginRendering(cb, &ri);
      vkCmdSetViewport(cb, 0, 1, &vp);
      vkCmdSetScissor(cb, 0, 1, &sc);
      if (st->kind == CP_DJ_DISJOINT) {
         float col[4];
         gb_cp_disjoint_color(i, seed, 0, col);
         vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->gfx_plain.pipe);
         vkCmdPushConstants(cb, st->gfx_plain.layout, st->gfx_plain.push_stages, 0, sizeof(col), col);
      } else if (st->kind == CP_DJ_UAB) {
         struct { float col[4]; uint32_t slot; } pc;
         gb_cp_disjoint_color(i, seed, 0, pc.col);
         pc.slot = i & 3u;
         vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->uab_pipe);
         vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->uab_layout, 0, 1, &st->uab_set, 0, NULL);
         vkCmdPushConstants(cb, st->uab_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
      } else {
         vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->cdm_gfx_pipe);
         vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->cdm_gfx_layout, 0, 1, &st->cdm_gfx_set, 0, NULL);
         vkCmdPushConstants(cb, st->cdm_gfx_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(uint32_t), &i);
      }
      vkCmdDraw(cb, 3, 1, 0, 0);
      vkCmdEndRendering(cb);
   }
}

static void
cp_disjoint_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 24);
   gb_derive_rate(r, "kpass_s", "kpass/s", us, (double)passes * 1e3);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_disjoint_check(struct gb_vk *vk, void *p, struct gb_check *chk)
{
   struct cp_disjoint_state *st = p;
   uint32_t seed = (uint32_t)(st->last_k & 31u);
   size_t bytes = (size_t)st->w * st->h * 4u;
   uint8_t *got = malloc(bytes);
   if (!got) gb_die("disjoint_att_barriers readback alloc failed");
   uint32_t check_idxs[3] = {0u, st->passes / 2u, st->passes - 1u};
   chk->done = true;
   chk->valid = true;
   chk->crc = 0u;
   for (int ci = 0; ci < 3 && chk->valid; ci++) {
      uint32_t idx = check_idxs[ci];
      float expect[4];
      gb_cp_disjoint_color(idx, seed, st->kind == CP_DJ_CDM_FEED ? 1 : 0, expect);
      if (st->kind == CP_DJ_UAB) {
         uint8_t tpx[4];
         gb_cp_disjoint_uab_texel(idx & 3u, tpx);
         for (int c = 0; c < 3; c++)
            expect[c] = expect[c] * 0.5f + ((float)tpx[c] / 255.0f) * 0.5f;
      }
      gb_img_readback(vk, &st->rts[idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got, 4u);
      struct gb_check one = {0};
      gb_cp_disjoint_check_rgba8(&one, got, st->w, st->h, expect, 2);
      chk->crc ^= one.crc;
      chk->valid = one.valid;
   }
   chk->expected = chk->crc;
   free(got);
}

static const char *const cp_disjoint_params[] = {"kind", "passes", "res", NULL};
static const struct gb_stream_test t_render_disjoint_att_barriers = {
   .name = "render.disjoint_att_barriers",
   .known_params = cp_disjoint_params,
   .default_depths = {1, 4}, .ndefault = 2,
   .single_queue = true,
   .setup = cp_disjoint_setup,
   .teardown = cp_disjoint_teardown,
   .record = cp_disjoint_record,
   .derive = cp_disjoint_derive,
   .check = cp_disjoint_check,
};

int gb_run_render_disjoint_att_barriers(const struct gb_opts *o)
{
   if (o->mode == GB_MODE_QUEUES) {
      const int *depths = o->ndepths ? o->depths : t_render_disjoint_att_barriers.default_depths;
      int nd = o->ndepths ? o->ndepths : t_render_disjoint_att_barriers.ndefault;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "mode=queues would share writable targets");
      return 0;
   }
   return gb_run_stream_test(o, &t_render_disjoint_att_barriers);
}

/* ==================== 6. desc.pool_churn (Vulkan-only) ==================== */

#define CP_DESC_CHURN_SEED 0x6au

struct cp_desc_slot {
   VkDescriptorPool pool;
   struct gb_buf out_buf;
   VkDescriptorSet *sets;
};

struct cp_desc_state {
   struct gb_vk *vk;
   uint32_t sets, batch;
   struct gb_buf ubo, src_buf;
   struct gb_img src_tex;
   VkSampler smp;
   VkDescriptorSetLayout dsl;
   VkPipelineLayout layout;
   VkPipeline pipe;
   struct cp_desc_slot *slots;
   int slot_count;
   uint32_t ref[32];
   uint32_t ref_crc;
};

static void *
cp_desc_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   long sets = gb_param_int(o, "sets", 512);
   long batch = gb_param_int(o, "batch", 1);
   if (sets < 16 || sets > 4096) {
      snprintf(err, n, "sets must be 16..4096");
      return NULL;
   }
   if (batch != 1 && batch != 8 && batch != 16) {
      snprintf(err, n, "batch must be 1, 8 or 16");
      return NULL;
   }
   struct cp_desc_state *st = calloc(1, sizeof(*st));
   st->vk = vk;
   st->sets = (uint32_t)sets;
   st->batch = (uint32_t)batch;

   gb_buf_create(vk, 16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &st->ubo);
   uint32_t uval[4] = {101u, 0u, 0u, 0u};
   memcpy(st->ubo.map, uval, sizeof(uval));

   gb_buf_create(vk, 32 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &st->src_buf);
   uint32_t *sdata = st->src_buf.map;
   for (uint32_t i = 0; i < 32u; i++) sdata[i] = 17u + i * 3u;

   uint8_t tex_data[4 * 4 * 4];
   for (int i = 0; i < 16; i++) {
      tex_data[i * 4 + 0] = 73u; tex_data[i * 4 + 1] = 128u;
      tex_data[i * 4 + 2] = 64u; tex_data[i * 4 + 3] = 255u;
   }
   gb_img_create(vk, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->src_tex);
   cp_upload_img2d(vk, &st->src_tex, tex_data, 4u,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   st->smp = cp_make_sampler(vk, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

   for (uint32_t i = 0; i < 32u; i++)
      st->ref[i] = 101u + (17u + i * 3u) + 73u + CP_DESC_CHURN_SEED + i * 7u;
   st->ref_crc = gb_crc32(st->ref, sizeof(st->ref));

   VkDescriptorSetLayoutBinding bs[4] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = bs};
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->dsl));

   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
   VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &st->dsl,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout));

   VkShaderModule sm = gb_shader(vk, GB_SPV(cp_desc_churn_comp));
   VkComputePipelineCreateInfo cci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"},
      .layout = st->layout};
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cci, NULL, &st->pipe));
   vkDestroyShaderModule(vk->dev, sm, NULL);
   return st;
}

static void
cp_desc_free_slots(struct gb_vk *vk, struct cp_desc_state *st)
{
   for (int i = 0; i < st->slot_count; i++) {
      if (st->slots[i].pool) vkDestroyDescriptorPool(vk->dev, st->slots[i].pool, NULL);
      gb_buf_destroy(vk, &st->slots[i].out_buf);
      free(st->slots[i].sets);
   }
   free(st->slots);
   st->slots = NULL;
   st->slot_count = 0;
}

static void
cp_desc_reset(struct gb_vk *vk, void *p, int count)
{
   struct cp_desc_state *st = p;
   if (st->slot_count != count) {
      cp_desc_free_slots(vk, st);
      st->slots = calloc((size_t)count, sizeof(*st->slots));
      st->slot_count = count;
      VkDescriptorPoolSize ps[3] = {
         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, st->sets},
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, st->sets * 2u},
         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, st->sets},
      };
      /* Linear pool without FREE_DESCRIPTOR_SET_BIT (exercises bump allocator & freelist). */
      VkDescriptorPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = st->sets, .poolSizeCount = 3, .pPoolSizes = ps};
      for (int i = 0; i < count; i++) {
         GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &pci, NULL, &st->slots[i].pool));
         gb_buf_create(vk, sizeof(st->ref), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       true, &st->slots[i].out_buf);
         st->slots[i].sets = calloc(st->sets, sizeof(VkDescriptorSet));
      }
   }
   for (int i = 0; i < count; i++)
      memset(st->slots[i].out_buf.map, 0xff, 32 * sizeof(uint32_t));
}

static void
cp_desc_teardown(struct gb_vk *vk, void *p)
{
   struct cp_desc_state *st = p;
   vkDestroyPipeline(vk->dev, st->pipe, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout, NULL);
   cp_desc_free_slots(vk, st);
   vkDestroyDescriptorSetLayout(vk->dev, st->dsl, NULL);
   vkDestroySampler(vk->dev, st->smp, NULL);
   gb_img_destroy(vk, &st->src_tex);
   gb_buf_destroy(vk, &st->src_buf);
   gb_buf_destroy(vk, &st->ubo);
   free(st);
}

static void
cp_desc_record(void *p, VkCommandBuffer cb, int output)
{
   struct cp_desc_state *st = p;
   struct cp_desc_slot *sl = &st->slots[output];
   GB_VK_CHECK(vkResetDescriptorPool(st->vk->dev, sl->pool, 0));

   VkDescriptorSetLayout dsls[16];
   for (uint32_t j = 0; j < st->batch; j++) dsls[j] = st->dsl;
   for (uint32_t i = 0; i < st->sets; ) {
      uint32_t n = st->sets - i;
      if (n > st->batch) n = st->batch;
      VkDescriptorSetAllocateInfo sai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = sl->pool, .descriptorSetCount = n, .pSetLayouts = dsls};
      GB_VK_CHECK(vkAllocateDescriptorSets(st->vk->dev, &sai, &sl->sets[i]));
      i += n;
   }

   VkDescriptorBufferInfo bi_u = {st->ubo.buf, 0, VK_WHOLE_SIZE};
   VkDescriptorBufferInfo bi_in = {st->src_buf.buf, 0, VK_WHOLE_SIZE};
   VkDescriptorBufferInfo bi_out = {sl->out_buf.buf, 0, VK_WHOLE_SIZE};
   VkDescriptorImageInfo ii = {st->smp, st->src_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   for (uint32_t i = 0; i < st->sets; i++) {
      VkWriteDescriptorSet wr[4] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sl->sets[i], .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_u},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sl->sets[i], .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_in},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sl->sets[i], .dstBinding = 2,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_out},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sl->sets[i], .dstBinding = 3,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
      };
      vkUpdateDescriptorSets(st->vk->dev, 4, wr, 0, NULL);
   }

   uint32_t seed = CP_DESC_CHURN_SEED;
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->layout, 0, 1, &sl->sets[st->sets - 1u], 0, NULL);
   vkCmdPushConstants(cb, st->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(seed), &seed);
   vkCmdDispatch(cb, 1, 1, 1);
}

static void
cp_desc_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long sets = gb_param_int(o, "sets", 512);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, (us->v[i] * 1000.0) / (double)sets);
   gb_result_metric(r, "ns_per_set", "ns", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_desc_check(struct gb_vk *vk, void *p, int output, struct gb_check *chk)
{
   struct cp_desc_state *st = p;
   uint32_t got[32];
   gb_buf_readback(vk, &st->slots[output].out_buf, got, sizeof(got));
   gb_check_words(chk, got, st->ref, st->ref_crc, 32);
}

static const char *const cp_desc_params[] = {"sets", "batch", NULL};
static const struct gb_stream_test t_desc_pool_churn = {
   .name = "desc.pool_churn",
   .known_params = cp_desc_params,
   .default_depths = {1, 2}, .ndefault = 2,
   .setup = cp_desc_setup,
   .teardown = cp_desc_teardown,
   .reset_outputs = cp_desc_reset,
   .record_output = cp_desc_record,
   .derive = cp_desc_derive,
   .check_output = cp_desc_check,
};

int gb_run_desc_pool_churn(const struct gb_opts *o)
{
   return gb_run_stream_test(o, &t_desc_pool_churn);
}
