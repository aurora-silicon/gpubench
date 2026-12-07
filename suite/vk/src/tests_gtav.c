// SPDX-License-Identifier: GPL-2.0-only
/* GTA V / D3D12-on-Vulkan driver bottleneck microbenchmarks:
 *   render.storage_meta_discard  (repeated UNDEFINED->GENERAL compressed storage imageStore)
 *   render.aliased_heap_pipeline (VK_IMAGE_CREATE_ALIAS_BIT placed targets + layout decay + ALL_COMMANDS)
 *   compute.tile_reduce          (ordered per-tile min/max/sum through shared memory)
 *   compute.small_dispatches     (hundreds of small back-to-back dispatches with hoistable setup) */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gb_games_ref.h"
#include "gb_vk.h"
#include "shaders.h"
#include "tests.h"

/* Compares RGBA8 pixels, allowing `tol` per channel for unorm rounding.
 * crc is the observed image, expected is the CPU reference. */
static void
check_rgba8(struct gb_check *chk, const uint8_t *got, const uint8_t *want, size_t pixels, int tol)
{
   chk->done = true;
   chk->crc = gb_crc32(got, 4 * pixels);
   chk->expected = gb_crc32(want, 4 * pixels);
   chk->valid = true;
   for (size_t i = 0; i < 4 * pixels; i++) {
      if (abs((int)got[i] - (int)want[i]) > tol) {
         gb_log("output mismatch at pixel %zu channel %zu: got %u, want %u", i / 4, i % 4, got[i], want[i]);
         chk->valid = false;
         return;
      }
   }
}

static uint8_t
unorm8(float v)
{
   v = v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
   return (uint8_t)(v * 255.0f + 0.5f);
}

static bool
parse_gtav_res(const char *s, uint32_t *w, uint32_t *h)
{
   if (!strcmp(s, "native")) *w = 3024, *h = 1964;
   else if (!strcmp(s, "half")) *w = 1512, *h = 982;
   else if (!strcmp(s, "1080p")) *w = 1920, *h = 1080;
   else if (!strcmp(s, "720p")) *w = 1280, *h = 720;
   else return false;
   return true;
}

static uint32_t
find_mem_type(struct gb_vk *vk, uint32_t type_bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < vk->memprops.memoryTypeCount; i++) {
      if ((type_bits & (1u << i)) &&
          (vk->memprops.memoryTypes[i].propertyFlags & want) == want)
         return i;
   }
   gb_die("no matching memory type (bits=0x%x want=0x%x)", type_bits, want);
   return 0;
}

/* ==================== render.storage_meta_discard ==================== */

struct meta_discard_state {
   uint32_t w, h, passes;
   uint64_t last_k; /* k of the newest recorded submission */
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
   struct gb_pipe pipe;
};

static void *
meta_discard_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "half");
   long passes = gb_param_int(o, "passes", 16);
   uint32_t w, h;
   if (!parse_gtav_res(res_s, &w, &h)) {
      snprintf(err, n, "bad res %s (native|half|1080p|720p)", res_s);
      return NULL;
   }
   if (passes < 1 || passes > 128) {
      snprintf(err, n, "passes must be 1..128");
      return NULL;
   }
   struct meta_discard_state *st = calloc(1, sizeof(*st));
   st->w = w;
   st->h = h;
   st->passes = (uint32_t)passes;

   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   GB_VK_CHECK(vkCreateImage(vk->dev, &ici, NULL, &st->img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(vk->dev, st->img, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(vk, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   GB_VK_CHECK(vkAllocateMemory(vk->dev, &mai, NULL, &st->mem));
   GB_VK_CHECK(vkBindImageMemory(vk->dev, st->img, st->mem, 0));

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = st->img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   GB_VK_CHECK(vkCreateImageView(vk->dev, &ivci, NULL, &st->view));

   VkDescriptorSetLayoutBinding b0 = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &b0,
   };
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dslci, NULL, &st->pipe.dsl));
   VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &st->pipe.dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &plci, NULL, &st->pipe.layout));
   VkShaderModule sm = gb_shader(vk, GB_SPV(compress_store_comp));
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = sm,
         .pName = "main",
      },
      .layout = st->pipe.layout,
   };
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &st->pipe.pipe));
   vkDestroyShaderModule(vk->dev, sm, NULL);

   VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &dpci, NULL, &st->pipe.dpool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = st->pipe.dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &st->pipe.dsl,
   };
   GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &dsai, &st->pipe.set));
   VkDescriptorImageInfo dii = {
      .imageView = st->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = st->pipe.set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &dii,
   };
   vkUpdateDescriptorSets(vk->dev, 1, &wds, 0, NULL);
   return st;
}

static void
meta_discard_record(void *user, VkCommandBuffer cb, uint64_t k)
{
   struct meta_discard_state *st = user;
   st->last_k = k;
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe.pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe.layout,
                           0, 1, &st->pipe.set, 0, NULL);
   uint32_t gx = (st->w + 15u) / 16u;
   uint32_t gy = (st->h + 15u) / 16u;
   for (uint32_t p = 0; p < st->passes; p++) {
      gb_img_barrier(cb, st->img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      struct { int w; int h; float k; float pad; } pc = {
         (int)st->w, (int)st->h, (float)((k + p) & 15u) * 0.0625f, 0.0f
      };
      vkCmdPushConstants(cb, st->pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vkCmdDispatch(cb, gx, gy, 1);
   }
}

static void
meta_discard_teardown(struct gb_vk *vk, void *user)
{
   struct meta_discard_state *st = user;
   gb_pipe_destroy(vk, &st->pipe);
   vkDestroyImageView(vk->dev, st->view, NULL);
   vkDestroyImage(vk->dev, st->img, NULL);
   vkFreeMemory(vk->dev, st->mem, NULL);
   free(st);
}

static void
meta_discard_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 16);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

/* The last pass of the newest submission fully overwrites the image, and its
 * pattern depends on k, so output left by an older submission does not match. */
static void
meta_discard_check(struct gb_vk *vk, void *user, struct gb_check *chk)
{
   struct meta_discard_state *st = user;
   size_t pixels = (size_t)st->w * st->h;
   uint8_t *got = malloc(8 * pixels);
   if (!got)
      gb_die("output check allocation failed");
   uint8_t *want = got + 4 * pixels;
   float k = (float)((st->last_k + st->passes - 1) & 15u) * 0.0625f;
   for (uint32_t y = 0; y < st->h; y++) {
      for (uint32_t x = 0; x < st->w; x++) {
         float qx = floorf((float)x * 0.0625f) * 0.015625f;
         float qy = floorf((float)y * 0.0625f) * 0.015625f;
         uint8_t *px = want + 4 * ((size_t)y * st->w + x);
         px[0] = unorm8(qx + k - floorf(qx + k));
         px[1] = unorm8(qy + 0.25f - floorf(qy + 0.25f));
         px[2] = unorm8(qx + qy - floorf(qx + qy));
         px[3] = 255;
      }
   }
   struct gb_img im = {.img = st->img, .mem = st->mem, .view = st->view, .w = st->w, .h = st->h,
                       .fmt = VK_FORMAT_R8G8B8A8_UNORM};
   gb_img_readback(vk, &im, VK_IMAGE_LAYOUT_GENERAL, got, 4);
   check_rgba8(chk, got, want, pixels, 1);
   free(got);
}

static const char *const meta_discard_params[] = {"res", "passes", NULL};
static const struct gb_stream_test t_storage_meta_discard = {
   .name = "render.storage_meta_discard",
   .known_params = meta_discard_params,
   .default_depths = {1, 2},
   .ndefault = 2,
   .setup = meta_discard_setup,
   .teardown = meta_discard_teardown,
   .record = meta_discard_record,
   .derive = meta_discard_derive,
   .check = meta_discard_check,
};

static int
run_gtav_stream_test(const struct gb_opts *o, const struct gb_stream_test *t)
{
   if (o->mode != GB_MODE_QUEUES)
      return gb_run_stream_test(o, t);

   const int *depths = o->ndepths ? o->depths : t->default_depths;
   int ndepths = o->ndepths ? o->ndepths : t->ndefault;
   for (int i = 0; i < ndepths; i++)
      gb_result_simple(o, o->mode, depths[i], NULL, "skip",
                       "mode=queues would share writable targets");
   return 0;
}

int
gb_run_render_storage_meta_discard(const struct gb_opts *o)
{
   return run_gtav_stream_test(o, &t_storage_meta_discard);
}

/* ==================== render.aliased_heap_pipeline ==================== */

struct aliased_heap_state {
   uint32_t w, h, passes;
   uint64_t last_k; /* k of the newest recorded submission */
   VkDeviceMemory heap;
   VkImage imgs[2];
   VkImageView views[2];
   struct gb_pipe pipe;
};

static void *
aliased_heap_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "1080p");
   long passes = gb_param_int(o, "passes", 16);
   uint32_t w, h;
   if (!parse_gtav_res(res_s, &w, &h)) {
      snprintf(err, n, "bad res %s (native|half|1080p|720p)", res_s);
      return NULL;
   }
   if (passes < 2 || passes > 128) {
      snprintf(err, n, "passes must be 2..128");
      return NULL;
   }
   struct aliased_heap_state *st = calloc(1, sizeof(*st));
   st->w = w;
   st->h = h;
   st->passes = (uint32_t)passes;

   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkMemoryRequirements mr[2];
   for (int i = 0; i < 2; i++) {
      GB_VK_CHECK(vkCreateImage(vk->dev, &ici, NULL, &st->imgs[i]));
      vkGetImageMemoryRequirements(vk->dev, st->imgs[i], &mr[i]);
   }
   VkDeviceSize align = mr[1].alignment > 0 ? mr[1].alignment : 16384;
   VkDeviceSize off1 = (mr[0].size + align - 1) & ~(align - 1);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = off1 + mr[1].size,
      .memoryTypeIndex = find_mem_type(vk, mr[0].memoryTypeBits & mr[1].memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   GB_VK_CHECK(vkAllocateMemory(vk->dev, &mai, NULL, &st->heap));
   GB_VK_CHECK(vkBindImageMemory(vk->dev, st->imgs[0], st->heap, 0));
   GB_VK_CHECK(vkBindImageMemory(vk->dev, st->imgs[1], st->heap, off1));

   for (int i = 0; i < 2; i++) {
      VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = st->imgs[i],
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      GB_VK_CHECK(vkCreateImageView(vk->dev, &ivci, NULL, &st->views[i]));
   }
   gb_graphics_pipe(vk, GB_SPV(fs_vert), GB_SPV(color_frag),
                    VK_FORMAT_R8G8B8A8_UNORM, GB_BLEND_ALPHA, 16, &st->pipe);

   VkCommandBuffer cb = gb_oneshot_begin(vk);
   for (int i = 0; i < 2; i++) {
      gb_img_barrier(cb, st->imgs[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   }
   gb_oneshot_end(vk, cb);
   return st;
}

static void
aliased_heap_record(void *user, VkCommandBuffer cb, uint64_t k)
{
   struct aliased_heap_state *st = user;
   st->last_k = k;
   VkViewport vp = {0, 0, (float)st->w, (float)st->h, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {st->w, st->h}};
   for (uint32_t p = 0; p < st->passes; p++) {
      uint32_t idx = p & 1u;
      /* vkd3d-proton layout decay: GENERAL -> COLOR_ATTACHMENT before pass,
       * COLOR_ATTACHMENT -> GENERAL after pass, plus ALL_COMMANDS memory barrier. */
      gb_img_barrier(cb, st->imgs[idx], VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = st->views[idx],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = p < 2 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {st->w, st->h}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      vkCmdBeginRendering(cb, &ri);
      vkCmdSetViewport(cb, 0, 1, &vp);
      vkCmdSetScissor(cb, 0, 1, &sc);
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->pipe.pipe);
      float col[4] = {(float)((k + p) & 7u) * 0.1f, 0.25f, 0.5f, 0.5f};
      vkCmdPushConstants(cb, st->pipe.layout, st->pipe.push_stages, 0, sizeof(col), col);
      vkCmdDraw(cb, 3, 1, 0, 0);
      vkCmdEndRendering(cb);
      gb_img_barrier(cb, st->imgs[idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   }
}

static void
aliased_heap_teardown(struct gb_vk *vk, void *user)
{
   struct aliased_heap_state *st = user;
   gb_pipe_destroy(vk, &st->pipe);
   for (int i = 0; i < 2; i++) {
      vkDestroyImageView(vk->dev, st->views[i], NULL);
      vkDestroyImage(vk->dev, st->imgs[i], NULL);
   }
   vkFreeMemory(vk->dev, st->heap, NULL);
   free(st);
}

static void
aliased_heap_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 16);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

/* Each submission clears both targets in its first two passes, then blends
 * passes p, p + 2, ... into target p & 1, so the result depends only on the
 * newest submission's k. Blending rounds to unorm8 after every pass. */
static void
aliased_heap_check(struct gb_vk *vk, void *user, struct gb_check *chk)
{
   struct aliased_heap_state *st = user;
   size_t pixels = (size_t)st->w * st->h;
   uint8_t *got = malloc(8 * pixels);
   if (!got)
      gb_die("output check allocation failed");
   uint8_t *want = got + 4 * pixels;
   chk->done = true;
   chk->valid = true;
   for (uint32_t idx = 0; idx < 2 && chk->valid; idx++) {
      uint8_t d[4] = {0, 0, 0, 0};
      for (uint32_t p = idx; p < st->passes; p += 2) {
         float s[4] = {(float)((st->last_k + p) & 7u) * 0.1f, 0.25f, 0.5f, 0.5f};
         for (int c = 0; c < 3; c++)
            d[c] = unorm8(s[c] * s[3] + (float)d[c] / 255.0f * (1.0f - s[3]));
         d[3] = unorm8(s[3] + (float)d[3] / 255.0f * (1.0f - s[3]));
      }
      for (size_t i = 0; i < pixels; i++)
         memcpy(want + 4 * i, d, 4);
      struct gb_img im = {.img = st->imgs[idx], .view = st->views[idx], .w = st->w, .h = st->h,
                          .fmt = VK_FORMAT_R8G8B8A8_UNORM};
      gb_img_readback(vk, &im, VK_IMAGE_LAYOUT_GENERAL, got, 4);
      struct gb_check one = {0};
      /* Rounding may differ by one step per pass; the error halves each pass. */
      check_rgba8(&one, got, want, pixels, 2);
      chk->crc = idx ? chk->crc ^ one.crc : one.crc;
      chk->expected = idx ? chk->expected ^ one.expected : one.expected;
      chk->valid = one.valid;
   }
   free(got);
}

static const char *const aliased_heap_params[] = {"res", "passes", NULL};
static const struct gb_stream_test t_aliased_heap_pipeline = {
   .name = "render.aliased_heap_pipeline",
   .known_params = aliased_heap_params,
   .default_depths = {1, 2},
   .ndefault = 2,
   .setup = aliased_heap_setup,
   .teardown = aliased_heap_teardown,
   .record = aliased_heap_record,
   .derive = aliased_heap_derive,
   .check = aliased_heap_check,
};

int
gb_run_render_aliased_heap_pipeline(const struct gb_opts *o)
{
   return run_gtav_stream_test(o, &t_aliased_heap_pipeline);
}

/* ==================== render.gbuf_pre_gfx ==================== */
/* Multi-CB 4-MRT + D32F G-buffer submission in a single vkQueueSubmit2:
 *   kind=direct:   N CBs continuing the same 4-MRT+D32F pass with LOAD_OP_LOAD
 *                  + STORE_OP_STORE (measures cross-CB render packing & union EOT/ZLS)
 *   kind=skinning: each CB runs a buffer-only compute dispatch + COMPUTE->VERTEX
 *                  memory barrier before continuing the same 4-MRT+D32F G-buffer pass
 *                  (measures pre-graphics / skinning compute hoisting across CBs). */

static VkPipeline
make_mrt4_depth_pipe(struct gb_vk *vk, VkPipelineLayout layout, bool depth_write)
{
   VkShaderModule vs = gb_shader(vk, GB_SPV(fs_vert));
   VkShaderModule fs = gb_shader(vk, GB_SPV(compress_mrt4_frag));
   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .scissorCount = 1};
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS};
   VkPipelineColorBlendAttachmentState cba[4];
   for (int i = 0; i < 4; i++) {
      cba[i] = (VkPipelineColorBlendAttachmentState){
         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
   }
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 4, .pAttachments = cba};
   VkDynamicState dyn_s[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2, .pDynamicStates = dyn_s};
   VkFormat fmts[4] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_SFLOAT};
   VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 4, .pColorAttachmentFormats = fmts,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT};
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia,
      .pViewportState = &vp, .pRasterizationState = &rs,
      .pMultisampleState = &ms, .pDepthStencilState = &ds,
      .pColorBlendState = &cb, .pDynamicState = &dyn, .layout = layout};
   VkPipeline pipe = VK_NULL_HANDLE;
   GB_VK_CHECK(vkCreateGraphicsPipelines(vk->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));
   vkDestroyShaderModule(vk->dev, vs, NULL);
   vkDestroyShaderModule(vk->dev, fs, NULL);
   return pipe;
}

static void
gbuf_check(struct gb_vk *vk, const struct gb_img *target, uint32_t seed, struct gb_check *check)
{
   const size_t count = (size_t)target->w * target->h;
   const size_t bytes = count * sizeof(uint32_t);
   uint32_t *pixels = malloc(2 * bytes);
   if (!pixels)
      return;
   uint32_t *reference = pixels + count;
   /* R32_SFLOAT MRT 3 in compress_mrt4.frag uses an exact binary gradient. */
   for (uint32_t x = 0; x < target->w; x++) {
      float value = 0.25f + ((x / 16 + 4 * seed) % 64) * (1.0f / 128.0f);
      memcpy(&reference[x], &value, sizeof(value));
   }
   for (uint32_t y = 1; y < target->h; y++)
      memcpy(reference + (size_t)y * target->w, reference, target->w * sizeof(uint32_t));

   gb_img_readback(vk, target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixels, sizeof(uint32_t));
   gb_check_words(check, pixels, reference, gb_crc32(reference, bytes), count);
   free(pixels);
}

int
gb_run_render_gbuf_pre_gfx(const struct gb_opts *o)
{
   static const char *const known[] = {"res", "cbs", "kind", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "unknown param");
      return 0;
   }
   const char *res_s = gb_param(o, "res", "1080p");
   const char *kind = gb_param(o, "kind", "skinning");
   long cbs_l = gb_param_int(o, "cbs", 6);
   uint32_t w, h;
   if (!parse_gtav_res(res_s, &w, &h)) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "bad res (native|half|1080p|720p)");
      return 0;
   }
   bool do_skin = false;
   if (!strcmp(kind, "skinning")) do_skin = true;
   else if (!strcmp(kind, "direct")) do_skin = false;
   else {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "bad kind (direct|skinning)");
      return 0;
   }
   if (cbs_l < 2 || cbs_l > 16) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "cbs must be 2..16");
      return 0;
   }
   const int def_depths[2] = {1, 2};
   const int *depths = o->ndepths ? o->depths : def_depths;
   int ndepths = o->ndepths ? o->ndepths : 2;
   if (o->mode != GB_MODE_QUEUE) {
      for (int i = 0; i < ndepths; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip",
                          "render.gbuf_pre_gfx supports mode=queue only");
      return 0;
   }
   uint32_t ncbs = (uint32_t)cbs_l;

   struct gb_vk vk;
   if (gb_vk_create(&vk, o->device, 1) != 0) {
      gb_result_simple(o, o->mode, 1, NULL, "skip", "device init failed");
      return 0;
   }

   struct gb_img rt[4], depth_img;
   const VkFormat rt_fmts[4] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_SFLOAT};
   for (int i = 0; i < 4; i++) {
      VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      if (i == 3)
         usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      gb_img_create(&vk, w, h, rt_fmts[i], usage, &rt[i]);
   }
   gb_img_create_ex(&vk, w, h, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth_img);
   VkCommandBuffer init_cb = gb_oneshot_begin(&vk);
   for (int i = 0; i < 4; i++)
      gb_img_barrier(init_cb, rt[i].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkImageMemoryBarrier2 db = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
      .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .image = depth_img.img,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo dep_init = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &db};
   vkCmdPipelineBarrier2(init_cb, &dep_init);
   gb_oneshot_end(&vk, init_cb);

   VkPushConstantRange pcr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
   VkPipelineLayout gfx_layout;
   GB_VK_CHECK(vkCreatePipelineLayout(vk.dev, &plci, NULL, &gfx_layout));
   VkPipeline gfx_pipe_zw = make_mrt4_depth_pipe(&vk, gfx_layout, true);
   VkPipeline gfx_pipe_nozw = make_mrt4_depth_pipe(&vk, gfx_layout, false);

   struct gb_pipe skin_pipe = {0};
   struct gb_buf skin_buf = {0};
   if (do_skin) {
      gb_buf_create(&vk, 65536, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, &skin_buf);
      gb_compute_pipe(&vk, GB_SPV(light_comp), 1, 4, &skin_pipe);
      struct gb_buf *bs[1] = {&skin_buf};
      gb_pipe_set_buffers(&vk, &skin_pipe, bs, 1);
   }

   uint64_t W = (uint64_t)o->warmup_ms * 1000000ull;
   uint64_t R = (uint64_t)o->run_ms * 1000000ull;
   for (int di = 0; di < ndepths; di++) {
      int depth = depths[di];
      if (depth < 1 || depth > 8) {
         gb_result_simple(o, o->mode, depth, NULL, "skip",
                          "render.gbuf_pre_gfx supports depth 1..8");
         continue;
      }
      VkCommandPool pools[8];
      VkCommandBuffer cbs[8 * 16];
      VkSemaphore tl;
      VkSemaphoreTypeCreateInfo stci = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0};
      VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &stci};
      GB_VK_CHECK(vkCreateSemaphore(vk.dev, &sci, NULL, &tl));
      for (int s = 0; s < depth; s++) {
         VkCommandPoolCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex = vk.qfam};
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
      VkViewport vp = {0, 0, (float)w, (float)h, 0.0f, 1.0f};
      VkRect2D sc = {{0, 0}, {w, h}};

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

         uint64_t tr0 = gb_now_ns();
         GB_VK_CHECK(vkResetCommandPool(vk.dev, pools[s], 0));
         VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
         VkCommandBufferSubmitInfo cbsis[16];
         for (uint32_t c = 0; c < ncbs; c++) {
            VkCommandBuffer cb = cbs[(size_t)s * ncbs + c];
            GB_VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            if (do_skin) {
               uint32_t sv = (uint32_t)(k + c);
               vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, skin_pipe.pipe);
               vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, skin_pipe.layout,
                                       0, 1, &skin_pipe.set, 0, NULL);
               vkCmdPushConstants(cb, skin_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &sv);
               vkCmdDispatch(cb, 4, 1, 1);
               VkMemoryBarrier2 mb = {
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                                  VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                   VK_ACCESS_2_SHADER_READ_BIT |
                                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
               VkDependencyInfo di2 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                       .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
               vkCmdPipelineBarrier2(cb, &di2);
            }
            /* Attachment dependency between consecutive CBs (c > 0) and across
             * back-to-back submissions (c == 0) sharing the G-buffer targets. */
            VkMemoryBarrier2 att_mb = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
               .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
               .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
            VkDependencyInfo att_di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                       .memoryBarrierCount = 1, .pMemoryBarriers = &att_mb};
            vkCmdPipelineBarrier2(cb, &att_di);
            VkRenderingAttachmentInfo catts[4];
            for (int i = 0; i < 4; i++) {
               catts[i] = (VkRenderingAttachmentInfo){
                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                  .imageView = rt[i].view,
                  .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  .loadOp = c == 0 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                  .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
               };
            }
            VkRenderingAttachmentInfo datt = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = depth_img.view,
               .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               .loadOp = c == 0 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
               .clearValue = {.depthStencil = {1.0f, 0}},
            };
            VkRenderingInfo ri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {{0, 0}, {w, h}},
               .layerCount = 1,
               .colorAttachmentCount = 4, .pColorAttachments = catts,
               .pDepthAttachment = &datt};
            vkCmdBeginRendering(cb, &ri);
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdSetScissor(cb, 0, 1, &sc);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              (c & 1u) ? gfx_pipe_nozw : gfx_pipe_zw);
            float pc[4] = {(float)((k + c) & 15u) * 0.0625f, 0.25f, 0.5f, 1.0f};
            vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
            vkCmdDraw(cb, 3, 1, 0, 0);
            vkCmdEndRendering(cb);
            GB_VK_CHECK(vkEndCommandBuffer(cb));
            cbsis[c] = (VkCommandBufferSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
         }
         uint64_t tr1 = gb_now_ns();
         uint64_t sig_v = ++k;
         VkSemaphoreSubmitInfo sinfo = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = tl, .value = sig_v,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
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
            /* A failed wait is fatal: the pool may still have pending buffers. */
            GB_VK_CHECK(vkWaitSemaphores(vk.dev, &wi, 10ull * 1000000000ull));
         }
         vkDestroyCommandPool(vk.dev, pools[s], NULL);
      }
      vkDestroySemaphore(vk.dev, tl, NULL);

      struct gb_result res;
      gb_result_begin(&res, o, GB_MODE_QUEUE, depth, NULL);
      gb_result_run_info(&res, o->warmup_ms, o->runs, o->run_ms);
      bool complete_windows = true;
      for (int i = 0; i < pass.nwin; i++)
         complete_windows &= pass.win_count[i] > 0;
      if (!complete_windows) {
         gb_result_finish(&res, "fail", NULL, "one or more measured windows had no completions");
      } else {
         gb_result_stream_metrics(&res, &pass, NULL);
         struct gb_samples us = {0}, per = {0};
         gb_pass_rate(&pass, &us);
         for (size_t i = 0; i < us.n; i++)
            gb_samples_push(&per, us.v[i] / (double)ncbs);
         gb_result_metric(&res, "us_per_cb", "us", true, &per, false);
         gb_samples_free(&us);
         gb_samples_free(&per);
         gb_result_end_metrics(&res);
         struct gb_check check = {0};
         /* The last completed submission uses k - 1 and its last CB uses ncbs - 1. */
         uint32_t seed = (uint32_t)((k + ncbs - 2) & 15u);
         gbuf_check(&vk, &rt[3], seed, &check);
         gb_result_check(&res, &check);
         const char *failure = !check.done ? "readback allocation failed"
                              : !check.valid ? "G-buffer readback mismatch" : NULL;
         gb_result_finish(&res, failure ? "fail" : "ok", "us_per_submit", failure);
      }
      gb_pass_free(&pass);
   }

   if (do_skin) {
      gb_pipe_destroy(&vk, &skin_pipe);
      gb_buf_destroy(&vk, &skin_buf);
   }
   vkDestroyPipeline(vk.dev, gfx_pipe_zw, NULL);
   vkDestroyPipeline(vk.dev, gfx_pipe_nozw, NULL);
   vkDestroyPipelineLayout(vk.dev, gfx_layout, NULL);
   gb_img_destroy(&vk, &depth_img);
   for (int i = 0; i < 4; i++)
      gb_img_destroy(&vk, &rt[i]);
   gb_vk_destroy(&vk);
   return 0;
}

/* ==================== compute.tile_reduce ==================== */

/* GTA V Enhanced reduces every 16 x 16 tile of a full-resolution R32_UINT target to (min, max, sum)
 * once a frame: texelFetch behind an all() bounds test, an interleaved min/max pair array and a sum
 * array in shared memory, eight barrier-separated stages that keep the lower lane first, and one
 * image store from lane 0 (shaders/tile_reduce.glsl). tile=8 and tile=32 run the same reduction
 * over 6 and 10 stages. */

struct tile_reduce_output {
   struct gb_img img;
   VkDescriptorSet set;
};

struct tile_reduce_state {
   uint32_t w, h, tile, tx, ty;
   struct gb_img src;
   struct tile_reduce_output *outputs;
   int output_count;
   VkSampler smp;
   VkDescriptorSetLayout dsl;
   VkDescriptorPool dpool;
   VkPipelineLayout layout;
   VkPipeline pipe;
   uint32_t *ref;
   uint32_t ref_crc;
};

static void *
tile_reduce_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "native");
   long tile = gb_param_int(o, "tile", 16);
   uint32_t w, h;
   if (!parse_gtav_res(res_s, &w, &h)) {
      snprintf(err, n, "bad res %s (native|half|1080p|720p)", res_s);
      return NULL;
   }
   if (tile != 8 && tile != 16 && tile != 32) {
      snprintf(err, n, "tile must be 8, 16 or 32");
      return NULL;
   }
   if ((uint32_t)(tile * tile) > vk->props.limits.maxComputeWorkGroupInvocations ||
       (uint32_t)tile > vk->props.limits.maxComputeWorkGroupSize[0] ||
       (uint32_t)tile > vk->props.limits.maxComputeWorkGroupSize[1]) {
      snprintf(err, n, "device allows %u invocations per workgroup", vk->props.limits.maxComputeWorkGroupInvocations);
      return NULL;
   }
   const uint32_t *code = tile == 8 ? tile_reduce8_comp : tile == 16 ? tile_reduce16_comp : tile_reduce32_comp;
   size_t code_bytes = tile == 8 ? tile_reduce8_comp_size : tile == 16 ? tile_reduce16_comp_size : tile_reduce32_comp_size;

   struct tile_reduce_state *st = calloc(1, sizeof(*st));
   st->w = w;
   st->h = h;
   st->tile = (uint32_t)tile;
   st->tx = (w + st->tile - 1) / st->tile;
   st->ty = (h + st->tile - 1) / st->tile;
   size_t texels = (size_t)w * h;
   struct gb_buf stg;
   gb_buf_create(vk, texels * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &stg);
   gb_tile_reduce_fill_input(stg.map, w, h);
   st->ref = malloc((size_t)st->tx * st->ty * 16);
   st->ref_crc = gb_tile_reduce_ref(stg.map, w, h, st->tile, st->ref);

   gb_img_create(vk, w, h, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &st->src);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   gb_img_barrier(cb, st->src.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
   VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, 1}};
   vkCmdCopyBufferToImage(cb, stg.buf, st->src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
   gb_img_barrier(cb, st->src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   gb_oneshot_end(vk, cb);
   gb_buf_destroy(vk, &stg);

   VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   GB_VK_CHECK(vkCreateSampler(vk->dev, &sci, NULL, &st->smp));
   VkDescriptorSetLayoutBinding bs[2] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bs};
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->dsl));
   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
   VkPipelineLayoutCreateInfo lci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &st->dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout));
   VkShaderModule m = gb_shader(vk, code, code_bytes);
   VkComputePipelineCreateInfo cci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = m, .pName = "main"},
      .layout = st->layout,
   };
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cci, NULL, &st->pipe));
   vkDestroyShaderModule(vk->dev, m, NULL);
   return st;
}

static void
tile_reduce_free_outputs(struct gb_vk *vk, struct tile_reduce_state *st)
{
   vkDestroyDescriptorPool(vk->dev, st->dpool, NULL);
   for (int i = 0; i < st->output_count; i++) gb_img_destroy(vk, &st->outputs[i].img);
   free(st->outputs);
}

static void
tile_reduce_reset(struct gb_vk *vk, void *p, int count)
{
   struct tile_reduce_state *st = p;
   if (st->output_count != count) {
      tile_reduce_free_outputs(vk, st);
      st->outputs = calloc(count, sizeof(*st->outputs));
      st->output_count = count;
      VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count},
                                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, count}};
      VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                        .maxSets = count, .poolSizeCount = 2, .pPoolSizes = ps};
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &pci, NULL, &st->dpool));
      for (int i = 0; i < count; i++) {
         struct tile_reduce_output *out = &st->outputs[i];
         gb_img_create(vk, st->tx, st->ty, VK_FORMAT_R32G32B32A32_UINT,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       &out->img);
         VkDescriptorSetAllocateInfo sai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                            .descriptorPool = st->dpool, .descriptorSetCount = 1, .pSetLayouts = &st->dsl};
         GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &sai, &out->set));
         VkDescriptorImageInfo src_info = {st->smp, st->src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
         VkDescriptorImageInfo dst_info = {VK_NULL_HANDLE, out->img.view, VK_IMAGE_LAYOUT_GENERAL};
         VkWriteDescriptorSet wr[2] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &src_info},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dst_info},
         };
         vkUpdateDescriptorSets(vk->dev, 2, wr, 0, NULL);
      }
   }
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   VkClearColorValue poison = {.uint32 = {~0u, ~0u, ~0u, ~0u}};
   VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   for (int i = 0; i < count; i++) {
      VkImage img = st->outputs[i].img.img;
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
tile_reduce_teardown(struct gb_vk *vk, void *p)
{
   struct tile_reduce_state *st = p;
   vkDestroyPipeline(vk->dev, st->pipe, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout, NULL);
   tile_reduce_free_outputs(vk, st);
   vkDestroyDescriptorSetLayout(vk->dev, st->dsl, NULL);
   vkDestroySampler(vk->dev, st->smp, NULL);
   gb_img_destroy(vk, &st->src);
   free(st->ref);
   free(st);
}

static void
tile_reduce_record(void *p, VkCommandBuffer cb, int output)
{
   struct tile_reduce_state *st = p;
   uint32_t pc[2] = {st->w, st->h};
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->layout, 0, 1, &st->outputs[output].set, 0, NULL);
   vkCmdPushConstants(cb, st->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
   vkCmdDispatch(cb, st->tx, st->ty, 1);
}

static void
tile_reduce_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 3024, h = 1964;
   parse_gtav_res(gb_param(o, "res", "native"), &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
tile_reduce_check(struct gb_vk *vk, void *p, int output, struct gb_check *chk)
{
   struct tile_reduce_state *st = p;
   size_t words = (size_t)st->tx * st->ty * 4;
   uint32_t *got = malloc(words * sizeof(uint32_t));
   gb_img_readback(vk, &st->outputs[output].img, VK_IMAGE_LAYOUT_GENERAL, got, 16);
   gb_check_words(chk, got, st->ref, st->ref_crc, words);
   free(got);
}

static const char *const tile_reduce_params[] = {"res", "tile", NULL};
static const struct gb_stream_test t_compute_tile_reduce = {
   .name = "compute.tile_reduce",
   .known_params = tile_reduce_params,
   .default_depths = {1, 4}, .ndefault = 2,
   .setup = tile_reduce_setup,
   .teardown = tile_reduce_teardown,
   .reset_outputs = tile_reduce_reset,
   .record_output = tile_reduce_record,
   .derive = tile_reduce_derive,
   .check_output = tile_reduce_check,
};

int gb_run_compute_tile_reduce(const struct gb_opts *o) { return gb_run_stream_test(o, &t_compute_tile_reduce); }

/* ==================== compute.small_dispatches ==================== */

/* GTA V Enhanced's per-frame skinning compute: about 300 dispatches of a 32-thread workgroup shape,
 * 1..147 workgroups each, back to back with no barrier between them. Each dispatch's uniform-only
 * work (descriptor and constant loads in the game) runs before any of its threads, so on hardware
 * that computes it once per dispatch it is a fixed cost per dispatch. `pre` sets that work
 * (shaders/small_dispatch.glsl): 0, 32 or 128 uniform multiply-adds. Every dispatch writes its own
 * slice of its queue slot's storage buffer. Each slot's buffer is poisoned before a measurement
 * window and checked word for word after the window drains. */

struct small_dispatch_output {
   struct gb_buf buf;
   VkDescriptorSet set;
};

struct small_dispatch_state {
   uint32_t count, groups, pre;
   size_t words;
   struct gb_buf ubo;
   struct small_dispatch_output *outputs;
   int output_count;
   VkDescriptorSetLayout dsl;
   VkDescriptorPool dpool;
   VkPipelineLayout layout;
   VkPipeline pipe;
   uint32_t *ref;
   uint32_t ref_crc;
};

#define SMALL_DISPATCH_SEED 0x51u

static void *
small_dispatch_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   long count = gb_param_int(o, "count", 300);
   long groups = gb_param_int(o, "groups", 21);
   long pre = gb_param_int(o, "pre", 128);
   if (count < 1 || count > 4096) {
      snprintf(err, n, "count must be 1..4096");
      return NULL;
   }
   if (groups < 1 || groups > 4096) {
      snprintf(err, n, "groups must be 1..4096");
      return NULL;
   }
   if (pre != 0 && pre != 32 && pre != 128) {
      snprintf(err, n, "pre must be 0, 32 or 128");
      return NULL;
   }
   const uint32_t *code = pre == 0 ? small_dispatch_p0_comp : pre == 32 ? small_dispatch_p32_comp : small_dispatch_p128_comp;
   size_t code_bytes = pre == 0 ? small_dispatch_p0_comp_size
                       : pre == 32 ? small_dispatch_p32_comp_size : small_dispatch_p128_comp_size;

   struct small_dispatch_state *st = calloc(1, sizeof(*st));
   st->count = (uint32_t)count;
   st->groups = (uint32_t)groups;
   st->pre = (uint32_t)pre;
   st->words = (size_t)st->count * st->groups * 32;
   gb_buf_create(vk, 64 * 16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &st->ubo);
   gb_small_dispatch_fill_uniforms(st->ubo.map);
   st->ref = malloc(st->words * 4);
   st->ref_crc = gb_small_dispatch_ref(st->ubo.map, st->pre, st->count, st->groups, SMALL_DISPATCH_SEED, st->ref);

   VkDescriptorSetLayoutBinding bs[2] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bs};
   GB_VK_CHECK(vkCreateDescriptorSetLayout(vk->dev, &dci, NULL, &st->dsl));
   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
   VkPipelineLayoutCreateInfo lci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &st->dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   GB_VK_CHECK(vkCreatePipelineLayout(vk->dev, &lci, NULL, &st->layout));
   VkShaderModule m = gb_shader(vk, code, code_bytes);
   VkComputePipelineCreateInfo cci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = m, .pName = "main"},
      .layout = st->layout,
   };
   GB_VK_CHECK(vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cci, NULL, &st->pipe));
   vkDestroyShaderModule(vk->dev, m, NULL);
   return st;
}

static void
small_dispatch_free_outputs(struct gb_vk *vk, struct small_dispatch_state *st)
{
   vkDestroyDescriptorPool(vk->dev, st->dpool, NULL);
   st->dpool = VK_NULL_HANDLE;
   for (int i = 0; i < st->output_count; i++) gb_buf_destroy(vk, &st->outputs[i].buf);
   free(st->outputs);
   st->outputs = NULL;
   st->output_count = 0;
}

static void
small_dispatch_reset(struct gb_vk *vk, void *p, int count)
{
   struct small_dispatch_state *st = p;
   if (st->output_count != count) {
      small_dispatch_free_outputs(vk, st);
      st->outputs = calloc(count, sizeof(*st->outputs));
      st->output_count = count;
      VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, count},
                                   {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count}};
      VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                        .maxSets = count, .poolSizeCount = 2, .pPoolSizes = ps};
      GB_VK_CHECK(vkCreateDescriptorPool(vk->dev, &pci, NULL, &st->dpool));
      for (int i = 0; i < count; i++) {
         struct small_dispatch_output *out = &st->outputs[i];
         gb_buf_create(vk, st->words * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &out->buf);
         VkDescriptorSetAllocateInfo sai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                            .descriptorPool = st->dpool, .descriptorSetCount = 1, .pSetLayouts = &st->dsl};
         GB_VK_CHECK(vkAllocateDescriptorSets(vk->dev, &sai, &out->set));
         VkDescriptorBufferInfo ubo_info = {st->ubo.buf, 0, VK_WHOLE_SIZE};
         VkDescriptorBufferInfo out_info = {out->buf.buf, 0, VK_WHOLE_SIZE};
         VkWriteDescriptorSet wr[2] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo_info},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = out->set, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &out_info},
         };
         vkUpdateDescriptorSets(vk->dev, 2, wr, 0, NULL);
      }
   }
   /* The queues are idle here and the memory is host-coherent. */
   for (int i = 0; i < count; i++) memset(st->outputs[i].buf.map, 0xff, st->words * 4);
}

static void
small_dispatch_teardown(struct gb_vk *vk, void *p)
{
   struct small_dispatch_state *st = p;
   vkDestroyPipeline(vk->dev, st->pipe, NULL);
   vkDestroyPipelineLayout(vk->dev, st->layout, NULL);
   small_dispatch_free_outputs(vk, st);
   vkDestroyDescriptorSetLayout(vk->dev, st->dsl, NULL);
   gb_buf_destroy(vk, &st->ubo);
   free(st->ref);
   free(st);
}

static void
small_dispatch_record(void *p, VkCommandBuffer cb, int output)
{
   struct small_dispatch_state *st = p;
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st->layout, 0, 1, &st->outputs[output].set, 0, NULL);
   for (uint32_t d = 0; d < st->count; d++) {
      uint32_t pc[2] = {d * st->groups * 32, SMALL_DISPATCH_SEED};
      vkCmdPushConstants(cb, st->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
      vkCmdDispatch(cb, st->groups, 1, 1);
   }
}

static void
small_dispatch_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   /* Dispatches per microsecond = millions of dispatches per second. */
   gb_derive_rate(r, "mdisp_s", "Mdispatch/s", us, (double)gb_param_int(o, "count", 300));
}

static void
small_dispatch_check(struct gb_vk *vk, void *p, int output, struct gb_check *chk)
{
   (void)vk;
   struct small_dispatch_state *st = p;
   gb_check_words(chk, st->outputs[output].buf.map, st->ref, st->ref_crc, st->words);
}

static const char *const small_dispatch_params[] = {"count", "groups", "pre", NULL};
static const struct gb_stream_test t_compute_small_dispatches = {
   .name = "compute.small_dispatches",
   .known_params = small_dispatch_params,
   .default_depths = {1, 4}, .ndefault = 2,
   .setup = small_dispatch_setup,
   .teardown = small_dispatch_teardown,
   .reset_outputs = small_dispatch_reset,
   .record_output = small_dispatch_record,
   .derive = small_dispatch_derive,
   .check_output = small_dispatch_check,
};

int gb_run_compute_small_dispatches(const struct gb_opts *o) { return gb_run_stream_test(o, &t_compute_small_dispatches); }
