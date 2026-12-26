// SPDX-License-Identifier: GPL-2.0-only
/* render.material: one full-screen triangle with a large material shader, as big games have them. Its features sit in
 * nested ifs on constants, and it uses more constants than the driver can load ahead of the draw. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gb_vk.h"
#include "shaders.h"
#include "tests.h"

#define ENTRIES 1024u
#define FIRST_LINK 64u /* entries below hold the scale and the features' switches */
#define FEATURES 6u

struct mat_state {
   struct gb_pipe pipe;
   struct gb_buf table;
   uint32_t (*cpu_table)[4]; /* the check reads this: table.map may be uncached */
   struct gb_img img;
   uint32_t seed;
};

static uint32_t
mix(uint32_t v)
{
   v = (v ^ (v >> 16)) * 0x45d9f3bu;
   v = (v ^ (v >> 16)) * 0x45d9f3bu;
   return v ^ (v >> 16);
}

static void
fill_table(uint32_t (*d)[4], bool features)
{
   for (uint32_t i = 0; i < ENTRIES; i++) {
      d[i][0] = FIRST_LINK + mix(3 * i + 1) % (ENTRIES - FIRST_LINK);
      d[i][1] = FIRST_LINK + mix(3 * i + 2) % (ENTRIES - FIRST_LINK);
      d[i][2] = mix(3 * i + 3);
      d[i][3] = 0;
   }
   d[0][0] = 0x9e3779b1u;
   for (uint32_t i = 4; i < 4 + 4 * FEATURES; i++)
      d[i][0] = features;
}

#define U(i) (uint32_t)(i)
#define DX(i) d[i][0]
#define DY(i) d[i][1]
#define DZ(i) d[i][2]
#include "../../shaders/material_body.glsl"

static uint32_t
reference(const uint32_t (*d)[4], uint32_t x, uint32_t y, uint32_t seed)
{
   uint32_t h = x + (y << 12) + (seed << 24);
   uint32_t scale = DX(0);
   MATERIAL
   return h;
}

static bool
mat_res(const struct gb_opts *o, uint32_t *w, uint32_t *h)
{
   const char *res = gb_param(o, "res", "1080p");
   if (!strcmp(res, "1080p"))
      *w = 1920, *h = 1080;
   else if (!strcmp(res, "256"))
      *w = *h = 256;
   else
      return false;
   return true;
}

static void *
mat_setup(struct gb_vk *vk, const struct gb_opts *o, char *err, size_t n)
{
   const char *features = gb_param(o, "features", "on");
   uint32_t w, h;
   if (strcmp(features, "on") && strcmp(features, "off")) {
      snprintf(err, n, "features must be on or off");
      return NULL;
   }
   if (!mat_res(o, &w, &h)) {
      snprintf(err, n, "res must be 1080p or 256");
      return NULL;
   }
   struct mat_state *st = calloc(1, sizeof(*st));
   if (!st) gb_die("out of memory");
   gb_buf_create(vk, ENTRIES * 16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &st->table);
   st->cpu_table = malloc(ENTRIES * sizeof(*st->cpu_table));
   if (!st->cpu_table) gb_die("out of memory");
   fill_table(st->cpu_table, !strcmp(features, "on"));
   memcpy(st->table.map, st->cpu_table, ENTRIES * sizeof(*st->cpu_table));
   gb_img_create(vk, w, h, VK_FORMAT_R8G8B8A8_UNORM,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &st->img);
   VkCommandBuffer cb = gb_oneshot_begin(vk);
   gb_img_barrier(cb, st->img.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   gb_oneshot_end(vk, cb);
   gb_uniform_pipe(vk, GB_SPV(fs_vert), GB_SPV(material_frag), VK_FORMAT_R8G8B8A8_UNORM, 16, &st->pipe);
   VkDescriptorBufferInfo bi = {st->table.buf, 0, ENTRIES * 16};
   VkWriteDescriptorSet wr = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = st->pipe.set,
      .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi};
   vkUpdateDescriptorSets(vk->dev, 1, &wr, 0, NULL);
   return st;
}

static void
mat_teardown(struct gb_vk *vk, void *p)
{
   struct mat_state *st = p;
   gb_pipe_destroy(vk, &st->pipe);
   gb_buf_destroy(vk, &st->table);
   gb_img_destroy(vk, &st->img);
   free(st->cpu_table);
   free(st);
}

static void
mat_record(void *p, VkCommandBuffer cb, uint64_t k)
{
   struct mat_state *st = p;
   const float clear[4] = {0};
   uint32_t pc[4] = {st->seed = (uint32_t)k & 255u};
   gb_img_barrier(cb, st->img.img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   gb_begin_render(cb, &st->img, clear);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->pipe.pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, st->pipe.layout, 0, 1, &st->pipe.set, 0, NULL);
   vkCmdPushConstants(cb, st->pipe.layout, st->pipe.push_stages, 0, sizeof(pc), pc);
   vkCmdDraw(cb, 3, 1, 0, 0);
   vkCmdEndRendering(cb);
}

static void
mat_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 0, h = 0;
   mat_res(o, &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
mat_check(struct gb_vk *vk, void *p, struct gb_check *chk)
{
   struct mat_state *st = p;
   const size_t pixels = (size_t)st->img.w * st->img.h;
   uint32_t *got = malloc(4 * pixels), *want = malloc(4 * pixels);
   if (!got || !want) gb_die("out of memory");
   gb_img_readback(vk, &st->img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got, 4);
   for (size_t i = 0; i < pixels; i++)
      want[i] = reference((const uint32_t (*)[4])st->cpu_table, i % st->img.w, i / st->img.w, st->seed);
   gb_check_words(chk, got, want, gb_crc32(want, 4 * pixels), pixels);
   free(got);
   free(want);
}

static const char *const mat_params[] = {"features", "res", NULL};
static const struct gb_stream_test t_render_material = {
   .name = "render.material", .known_params = mat_params,
   .default_depths = {1, 2}, .ndefault = 2,
   .single_queue = true,
   .setup = mat_setup, .teardown = mat_teardown, .record = mat_record,
   .derive = mat_derive, .check = mat_check,
};

int
gb_run_render_material(const struct gb_opts *o)
{
   return gb_run_stream_test(o, &t_render_material);
}
