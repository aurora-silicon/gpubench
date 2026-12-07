// SPDX-License-Identifier: GPL-2.0-only
#include "asupdate.h"
#include "util.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Cells across x rows. Two triangles per cell: 108 to 6000 triangles, the spread of the game's
 * updatable bottom-level structures. None is square, so no check ray runs along a cell diagonal. */
static const uint16_t shapes[9][2] = {{6, 9},   {10, 12}, {12, 16}, {16, 20}, {20, 26},
                                      {24, 30}, {32, 36}, {32, 40}, {50, 60}};

#define PITCH 1.25f          /* instance grid pitch; a tile spans at most 1.05 */
#define RAYS_PER_PITCH 20u   /* check rays per pitch along x and y */
#define EDGE_EPS 1e-4f       /* in cells: rays this close to an edge or diagonal are not compared */

static float h01(uint32_t i, uint32_t k)
{
   uint32_t x = i * 0x9e3779b9u ^ (k + 1u) * 0x85ebca6bu;
   x ^= x >> 16;
   x *= 0x7feb352du;
   x ^= x >> 15;
   x *= 0x846ca68bu;
   x ^= x >> 16;
   return (float)(x >> 8) * (1.0f / 16777216.0f);
}

int rt_asu_build(rt_asu *a, uint32_t count)
{
   memset(a, 0, sizeof(*a));
   if (count < 1 || count > RT_ASU_MAX_COUNT) return -1;
   a->count = count;
   a->side = (uint32_t)ceil(sqrt((double)count));
   a->grid_rows = (count + a->side - 1) / a->side;
   a->b = calloc(count, sizeof(*a->b));
   if (!a->b) return -1;
   a->min_tris = UINT32_MAX;
   for (uint32_t i = 0; i < count; i++) {
      rt_asu_blas *b = &a->b[i];
      const uint16_t *s = shapes[(i * 4u) % 9u];
      b->cols = s[0];
      b->rows = s[1];
      b->ngeom = 1 + i % RT_ASU_MAX_GEOMS;
      b->vbase = a->nverts;
      b->nverts = (b->cols + 1) * (b->rows + 1);
      b->ibase = a->nindices;
      b->ntris = 2 * b->cols * b->rows;
      for (uint32_t g = 0; g < b->ngeom; g++) {
         uint32_t r0 = g * b->rows / b->ngeom, r1 = (g + 1) * b->rows / b->ngeom;
         b->geom_tri[g] = 2 * b->cols * r0;
         b->geom_ntris[g] = 2 * b->cols * (r1 - r0);
      }
      b->tx = (float)(i % a->side) * PITCH;
      b->ty = (float)(i / a->side) * PITCH;
      float *pa = b->pose[0], *pb = b->pose[1];
      pa[0] = 0.0f;  pa[1] = 0.0f;  pa[2] = 0.9f; pa[3] = 0.9f;
      pa[4] = 1.0f + 0.5f * h01(i, 0); pa[5] = 0.4f * (h01(i, 1) - 0.5f); pa[6] = 0.4f * (h01(i, 2) - 0.5f);
      pb[0] = 0.05f; pb[1] = 0.05f; pb[2] = 1.0f; pb[3] = 1.0f;
      pb[4] = 2.0f + 0.5f * h01(i, 3); pb[5] = 0.6f * (h01(i, 4) - 0.5f); pb[6] = 0.6f * (h01(i, 5) - 0.5f);
      a->nverts += b->nverts;
      a->nindices += 3 * b->ntris;
      a->ntris += b->ntris;
      a->ngeoms += b->ngeom;
      if (b->ntris < a->min_tris) a->min_tris = b->ntris;
      if (b->ntris > a->max_tris) a->max_tris = b->ntris;
   }
   a->pos[0] = malloc((size_t)a->nverts * 12);
   a->pos[1] = malloc((size_t)a->nverts * 12);
   a->indices = malloc((size_t)a->nindices * 4);
   if (!a->pos[0] || !a->pos[1] || !a->indices) {
      rt_asu_free(a);
      return -1;
   }
   for (uint32_t i = 0; i < count; i++) {
      const rt_asu_blas *b = &a->b[i];
      for (uint32_t p = 0; p < 2; p++) {
         const float *q = b->pose[p];
         float *v = a->pos[p] + (size_t)b->vbase * 3;
         for (uint32_t y = 0; y <= b->rows; y++)
            for (uint32_t x = 0; x <= b->cols; x++) {
               float u = (float)x / (float)b->cols, w = (float)y / (float)b->rows;
               *v++ = q[0] + q[2] * u;
               *v++ = q[1] + q[3] * w;
               *v++ = q[4] + q[5] * u + q[6] * w;
            }
      }
      uint32_t *ix = a->indices + b->ibase;
      for (uint32_t y = 0; y < b->rows; y++)
         for (uint32_t x = 0; x < b->cols; x++) {
            uint32_t v00 = y * (b->cols + 1) + x, v10 = v00 + 1, v01 = v00 + b->cols + 1, v11 = v01 + 1;
            *ix++ = v00; *ix++ = v10; *ix++ = v11;
            *ix++ = v00; *ix++ = v11; *ix++ = v01;
         }
   }
   rt_trav_rays *r = &a->rays;
   r->width = a->side * RAYS_PER_PITCH;
   r->nrays = r->width * a->grid_rows * RAYS_PER_PITCH;
   r->dx = r->dy = PITCH / (float)RAYS_PER_PITCH;
   r->x0 = r->y0 = -0.0131f;   /* keeps every ray at least 0.03 from a tile edge */
   r->tmax = 100.0f;
   r->pad = 0;
   return 0;
}

void rt_asu_free(rt_asu *a)
{
   free(a->b);
   free(a->pos[0]);
   free(a->pos[1]);
   free(a->indices);
   memset(a, 0, sizeof(*a));
}

static int near_edge(float x)
{
   float f = x - floorf(x);
   return f < EDGE_EPS || f > 1.0f - EDGE_EPS;
}

/* Expected hit distance of ray i (-1 = miss); returns 0 when the ray is too close to an edge. */
static int expect(const rt_asu *a, int pose, uint32_t i, float *t)
{
   const rt_trav_rays *r = &a->rays;
   /* the shaders' arithmetic */
   float x = r->x0 + ((float)(i % r->width) + 0.5f) * r->dx;
   float y = r->y0 + ((float)(i / r->width) + 0.5f) * r->dy;
   *t = -1.0f;
   if (x < 0.0f || y < 0.0f) return 1;
   uint32_t col = (uint32_t)(x / PITCH), row = (uint32_t)(y / PITCH);
   if (col >= a->side || row >= a->grid_rows || row * a->side + col >= a->count) return 1;
   const rt_asu_blas *b = &a->b[row * a->side + col];
   const float *q = b->pose[pose];
   float u = (x - b->tx - q[0]) / q[2], v = (y - b->ty - q[1]) / q[3];
   float eu = EDGE_EPS / (float)b->cols, ev = EDGE_EPS / (float)b->rows;
   if (fabsf(u) < eu || fabsf(u - 1.0f) < eu || fabsf(v) < ev || fabsf(v - 1.0f) < ev) return 0;
   if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) return 1;
   float cu = u * (float)b->cols, cv = v * (float)b->rows;
   if (near_edge(cu) || near_edge(cv) || fabsf((cu - floorf(cu)) - (cv - floorf(cv))) < EDGE_EPS) return 0;
   *t = q[4] + q[5] * u + q[6] * v + 1.0f;   /* rays start at z = -1 */
   return 1;
}

void rt_asu_compare(const rt_asu *a, int pose, const float *t, rt_asu_check *c)
{
   memset(c, 0, sizeof(*c));
   c->rays = a->rays.nrays;
   for (uint32_t i = 0; i < a->rays.nrays; i++) {
      float want;
      if (!expect(a, pose, i, &want)) continue;
      c->checked++;
      int hit = t[i] >= 0.0f, want_hit = want >= 0.0f;
      c->hits += hit;
      c->expected_hits += want_hit;
      int valid = want_hit ? isfinite(t[i]) && fabsf(t[i] - want) <= 1e-3f * (1.0f + want) : t[i] == -1.0f;
      c->mismatches += !valid;
      uint32_t ref[2] = {i, (uint32_t)want_hit};
      c->pose_crc[pose & 1] = rt_crc32(c->pose_crc[pose & 1], ref, sizeof(ref));
   }
}

void rt_asu_check_pose(const rt_asu *a, int pose, const float *t, rt_asu_check *total)
{
   rt_asu_check c;
   rt_asu_compare(a, pose, t, &c);
   total->rays += c.rays;
   total->checked += c.checked;
   total->hits += c.hits;
   total->expected_hits += c.expected_hits;
   total->mismatches += c.mismatches;
   total->pose_crc[pose & 1] = c.pose_crc[pose & 1];
}

uint32_t rt_asu_check_crc(const rt_asu_check *c)
{
   return rt_crc32(0, c->pose_crc, sizeof(c->pose_crc));
}

uint32_t rt_asu_guard_errors(const uint32_t *w, size_t nwords)
{
   uint32_t bad = 0;
   for (size_t i = 0; i < nwords; i++) bad += w[i] != RT_ASU_GUARD_WORD;
   return bad;
}
