// SPDX-License-Identifier: GPL-2.0-only
#include "rayflags.h"
#include "util.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const rt_rayflags_spec specs[RT_RF_KIND_COUNT] = {
   {
      .kind = RT_RF_OPAQUE_FIRST_CULL_BACK,
      .name = "opaque_first_cull_back",
      .ray_flags = RT_RF_FLAG_OPAQUE | RT_RF_FLAG_TERMINATE_FIRST | RT_RF_FLAG_CULL_BACK,
      .terminate_first = 1,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_OPAQUE_CULL_BACK,
      .name = "opaque_cull_back",
      .ray_flags = RT_RF_FLAG_OPAQUE | RT_RF_FLAG_CULL_BACK,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_OPAQUE_CULL_FRONT,
      .name = "opaque_cull_front",
      .ray_flags = RT_RF_FLAG_OPAQUE | RT_RF_FLAG_CULL_FRONT,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_OPAQUE_FIRST,
      .name = "opaque_first",
      .ray_flags = RT_RF_FLAG_OPAQUE | RT_RF_FLAG_TERMINATE_FIRST,
      .terminate_first = 1,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_CULL_NO_OPAQUE_CULL_BACK,
      .name = "cull_no_opaque_cull_back",
      .ray_flags = RT_RF_FLAG_CULL_NO_OPAQUE | RT_RF_FLAG_CULL_BACK,
      .mixed_opacity = 1,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_DYNAMIC_FLAGS,
      .name = "dynamic_flags",
      .ray_flags = RT_RF_FLAG_TERMINATE_FIRST,
      .dynamic_flags = 1,
      .terminate_first = 1,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_OPAQUE_NONE,
      .name = "opaque_none",
      .ray_flags = RT_RF_FLAG_OPAQUE,
      .compact_scs_eligible = 1,
   },
   {
      .kind = RT_RF_ANYHIT_FALLBACK,
      .name = "anyhit_fallback",
      .ray_flags = RT_RF_FLAG_CULL_BACK,
      .anyhit = 1,
      .mixed_opacity = 1,
      .compact_scs_eligible = 0,
   },
};

const rt_rayflags_spec *rt_rayflags_find(const char *name)
{
   if (!name) return NULL;
   for (int i = 0; i < RT_RF_KIND_COUNT; i++)
      if (!strcmp(specs[i].name, name)) return &specs[i];
   return NULL;
}

int rt_rayflags_validate(uint32_t layers, uint32_t rays)
{
   if (layers < RT_RF_MIN_LAYERS || layers > RT_RF_MAX_LAYERS || (layers & 3u) != 0u) return -1;
   if (rays < 1u) return -1;
   return 0;
}

void rt_rayflags_init_pc(const rt_rayflags_spec *spec, uint32_t layers, uint32_t rays, rt_rayflags_pc *pc)
{
   memset(pc, 0, sizeof(*pc));
   float tilt = (float)layers * RT_RF_DZ;
   pc->nrays = rays;
   pc->nhit = rays >= 16u ? (rays * 15u) / 16u : rays;
   pc->width = 512u;
   pc->tris_per_layer = RT_RF_TRIS_PER_LAYER;
   pc->tmax = RT_RF_Z0 + (float)layers * RT_RF_DZ + 2.0f * tilt + 10.0f;
   pc->ray_flags = spec ? spec->ray_flags : 0u;
}

static float *emit_tri(float *o, const float a[3], const float b[3], const float c[3])
{
   memcpy(o, a, 12);
   memcpy(o + 3, b, 12);
   memcpy(o + 6, c, 12);
   return o + 9;
}

int rt_rayflags_gen_blas(uint32_t layers, int front_facing, float **pos, uint32_t *ntris)
{
   if (rt_rayflags_validate(layers, 1u)) {
      *pos = NULL;
      *ntris = 0;
      return -1;
   }
   uint32_t nlayers = layers / RT_RF_INSTANCES;
   uint32_t total = nlayers * RT_RF_TRIS_PER_LAYER;
   float *buf = malloc((size_t)total * 9u * sizeof(float));
   if (!buf) {
      *pos = NULL;
      *ntris = 0;
      return -1;
   }
   float tilt = (float)layers * RT_RF_DZ;
   float *o = buf;
   for (uint32_t m = 0; m < nlayers; m++) {
      float z_left = RT_RF_Z0 + (float)(m * RT_RF_INSTANCES) * RT_RF_DZ;
      float z_right = z_left + 2.0f * tilt;
      for (uint32_t s = 0; s < RT_RF_STRIPS; s++) {
         float y0 = (float)s / (float)RT_RF_STRIPS;
         float y1 = (float)(s + 1u) / (float)RT_RF_STRIPS;
         float p00[3] = {-1.0f, y0, z_left};
         float p10[3] = {1.0f, y0, z_right};
         float p01[3] = {-1.0f, y1, z_left};
         float p11[3] = {1.0f, y1, z_right};
         if (front_facing) {
            /* Front-facing to +z rays in Vulkan RT: geometric normal cross(e1, e2) points toward
             * the ray origin (-z), so dot(+z, cross(e1, e2)) < 0 (CW viewed from z = 0). */
            o = emit_tri(o, p00, p11, p10);
            o = emit_tri(o, p00, p01, p11);
         } else {
            /* Back-facing to +z rays: geometric normal points away (+z), dot(+z, cross(e1, e2)) > 0. */
            o = emit_tri(o, p00, p10, p11);
            o = emit_tri(o, p00, p11, p01);
         }
      }
   }
   *pos = buf;
   *ntris = total;
   return 0;
}

static int layer_allowed(const rt_rayflags_spec *spec, uint32_t id, uint32_t k)
{
   int is_front = (k & 1u) != 0u;
   switch (spec->kind) {
   case RT_RF_OPAQUE_FIRST_CULL_BACK:
      return is_front;
   case RT_RF_OPAQUE_FIRST:
      return 1;
   case RT_RF_DYNAMIC_FLAGS:
      return (id & 1u) != 0u ? is_front : !is_front;
   default:
      return 0;
   }
}

static uint32_t expected_closest_layer(const rt_rayflags_spec *spec, uint32_t id)
{
   switch (spec->kind) {
   case RT_RF_OPAQUE_NONE:
   case RT_RF_OPAQUE_CULL_FRONT:
      return 0u;
   case RT_RF_OPAQUE_CULL_BACK:
      return 1u;
   case RT_RF_CULL_NO_OPAQUE_CULL_BACK:
      return 3u;
   case RT_RF_ANYHIT_FALLBACK:
      return (id & 1u) == 0u ? 1u : 3u;
   default:
      return 0u;
   }
}

void rt_rayflags_verify(const rt_rayflags_spec *spec, uint32_t layers, const rt_rayflags_pc *pc, const float *t,
                        rt_rayflags_check *out)
{
   memset(out, 0, sizeof(*out));
   out->rays = pc->nrays;
   const float tilt = (float)layers * RT_RF_DZ;
   const uint32_t gh = pc->nhit ? (pc->nhit + pc->width - 1u) / pc->width : 1u;
   uint32_t crc = 0;

   for (uint32_t id = 0; id < pc->nrays; id++) {
      float got = t[id];
      if (id >= pc->nhit) {
         out->checked++;
         uint8_t tag = 0xffu;
         crc = rt_crc32(crc, &tag, 1);
         if (got >= 0.0f) out->hits++;
         if (!(got == -1.0f)) out->mismatches++;
         continue;
      }
      uint32_t gx = id % pc->width;
      uint32_t gy = id / pc->width;
      float x = 0.05f + ((float)gx + 0.5f) / (float)pc->width * 0.90f;
      float y = 0.015f + ((float)gy + 0.5f) / (float)gh * 0.97f;
      float sy = y * (float)RT_RF_STRIPS;
      if (fabsf(sy - roundf(sy)) < 1e-4f) continue;

      out->checked++;
      out->expected_hits++;
      if (got >= 0.0f) out->hits++;

      float base_t = RT_RF_Z0 + tilt * (x + 1.0f);
      if (spec->terminate_first) {
         uint8_t tag = (uint8_t)(0x80u | ((spec->kind == RT_RF_DYNAMIC_FLAGS ? (id & 1u) : (uint32_t)spec->kind) & 0x3fu));
         crc = rt_crc32(crc, &tag, 1);
         if (!(got >= 0.0f)) {
            out->mismatches++;
            continue;
         }
         float kf = (got - base_t) / RT_RF_DZ;
         long kl = lroundf(kf);
         if (kl < 0 || (uint32_t)kl >= layers || !layer_allowed(spec, id, (uint32_t)kl)) {
            out->mismatches++;
            continue;
         }
         float exp_t = base_t + (float)kl * RT_RF_DZ;
         if (!(fabsf(got - exp_t) < 1e-3f)) out->mismatches++;
      } else {
         uint32_t k = expected_closest_layer(spec, id);
         uint8_t tag = (uint8_t)k;
         crc = rt_crc32(crc, &tag, 1);
         float exp_t = base_t + (float)k * RT_RF_DZ;
         if (!(fabsf(got - exp_t) < 1e-3f)) out->mismatches++;
      }
   }
   out->crc = crc;
}
