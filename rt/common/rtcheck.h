// SPDX-License-Identifier: GPL-2.0-only
/* rt.scene output check, shared by both executors.
 *
 * The census frame (frame 0, after the timed windows) runs the reflection pass with a check
 * variant of its pipeline (specialization constant / function constant CHECK). For a fixed grid of
 * sample pixels (up to RT_CHECK_GX x RT_CHECK_GY, the same pixels on every API) it writes one record
 * per pixel after the ray counters: whether the pixel is covered, its primary shadow hit, its
 * reflective flag, its ray counts, and for every reflection ray (rpp x bounces, the first
 * RT_CHECK_RAYS) the hit instance and primitive and the hit's shadow result. The timed frames use the
 * pipeline without the check code.
 *
 * The CPU traces the same pixels against the same scene (common/scene.c geometry, the water deformed
 * at t = 0, the frame-0 transforms) with its own BVH in double precision, shading the paths exactly
 * as shaders/rtshade.glsl does. It traces every path five times: once as is and four times with the
 * primary ray, the surface normal and each hit normal nudged (well beyond the G-buffer's half-float
 * normal error). An item (coverage, shadow hit, hit instance, primitive, ray count) is compared only
 * where all five traces agree, so legitimate float and traversal differences at edges and
 * silhouettes are skipped instead of failing. The row is valid when every sample record was written,
 * at least half of the samples are comparable, at most one plus 1% of the compared samples, of the
 * compared reflection rays and of the compared reflection hits differ, and the frame's ray counters
 * and reflective-pixel fraction are within tolerance of the CPU's estimate from the samples. The CRC covers the CPU reference (coverage, shadows, reflective flags, ray counts, hit
 * instances, comparison masks), not the GPU output, so it is the same for every driver and API of the
 * same configuration. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "json.h"
#include "params.h"
#include "scene.h"

#define RT_CHECK_GX 64u
#define RT_CHECK_GY 36u
#define RT_CHECK_RAYS 16u                        /* reflection rays recorded per sample */
#define RT_CHECK_REC (2u + 2u * RT_CHECK_RAYS)   /* words per sample record */
#define RT_CHECK_TAG 0x5c000000u                 /* header tag: the record was written */
#define RT_CHECK_POISON 0xffffffffu              /* every record word before the census */

/* Sample grid of a W x H image: sample (i, j) is pixel (i * sx + sx / 2, j * sy + sy / 2). */
static inline void rt_check_grid(uint32_t w, uint32_t h, uint32_t *sx, uint32_t *sy, uint32_t *gx, uint32_t *gy)
{
   *gx = w < RT_CHECK_GX ? w : RT_CHECK_GX;
   *gy = h < RT_CHECK_GY ? h : RT_CHECK_GY;
   *sx = *gx ? w / *gx : 0;
   *sy = *gy ? h / *gy : 0;
   if (*sx > 255) *sx = 255;
   if (*sy > 255) *sy = 255;
}

/* The grid packed for the shaders (frame UBO ip2.w on the census frame): sx | sy << 8 | gx << 16 | gy << 24. */
static inline uint32_t rt_check_ubo_word(uint32_t w, uint32_t h)
{
   uint32_t sx, sy, gx, gy;
   rt_check_grid(w, h, &sx, &sy, &gx, &gy);
   return sx | sy << 8 | gx << 16 | gy << 24;
}

/* 32-bit words of sample records the census writes after the four ray counters. */
static inline size_t rt_check_words(uint32_t w, uint32_t h)
{
   uint32_t sx, sy, gx, gy;
   rt_check_grid(w, h, &sx, &sy, &gx, &gy);
   return (size_t)gx * gy * RT_CHECK_REC;
}

typedef struct rt_check rt_check;

typedef struct rt_check_result {
   uint32_t samples;            /* sample pixels */
   uint32_t compared;           /* samples with a comparable coverage result */
   uint32_t mismatched;         /* compared samples with any differing item */
   uint32_t unwritten;          /* sample records still poisoned after the census */
   uint32_t rays_compared;      /* reflection rays compared (hit instance or miss, shadow result) */
   uint32_t rays_mismatched;
   uint32_t hits_compared;      /* of those, rays whose reference hits an instance */
   uint32_t hits_mismatched;
   uint32_t prims_compared;     /* hits also compared by primitive */
   uint64_t rays[3];            /* GPU counters: primary shadow, reflection, secondary shadow */
   double rays_expected[3];     /* CPU estimate from the samples */
   double refl_frac, refl_frac_expected;
   int rays_ok, refl_ok;
   uint32_t crc;                /* CRC of the CPU reference */
   int exe_geometry;            /* traced on the executor's scene (its structure differed from scene_ref.c's) */
   int valid;
   int first_bad;               /* first mismatching sample, or -1 */
} rt_check_result;

/* Builds the CPU reference of the census frame (BVHs and the reference paths). NULL on failure. */
rt_check *rt_check_create(const rt_scene *s, const rt_params *p);
void rt_check_free(rt_check *c);
/* Compares the census output: records (rt_check_words() words after the counters), the counters
 * (primary shadow, reflection, secondary shadow) and the RGBA8 image (for the reflective flags). */
void rt_check_compare(const rt_check *c, const uint32_t *records, const uint32_t counters[3], const uint8_t *rgba,
                      rt_check_result *r);
/* Emits the "check" object. */
void rt_check_json(rt_json *j, const rt_check_result *r);
