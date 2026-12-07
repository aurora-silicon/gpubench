// SPDX-License-Identifier: GPL-2.0-only
/* rt.asupdate: many small updatable bottom-level structures refit every frame, then a top-level
 * rebuild over one instance per structure (the ray-tracing frame of GTA V Enhanced, about 200
 * bottom-level updates a frame). Shared by both executors.
 *
 * Structure i is a flat grid of cols x rows cells (two triangles each) split into 1..4 geometries
 * (row bands, like the one to four geometries of the game's structures). Shapes run from 108 to
 * 6000 triangles; the default 207 structures come to 338,468 triangles. Each structure has two
 * poses, A (frame 0, 2, ...) and B (frame 1, 3, ...): different tilted planes over different
 * footprints, so a structure that is not really updated, or keeps stale bounds, is hit in the wrong
 * place. Instance i translates structure i onto a grid with gaps between the tiles.
 *
 * The check traces a grid of parallel rays along +z (common/trav.h, shaders/trav.comp and trav in
 * shaders/rt.metal) and compares every hit distance with the analytic plane of the submitted pose. Rays within
 * 1e-4 cell of a tile edge, a cell edge or a cell diagonal are not compared. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "trav.h"

#define RT_ASU_MAX_COUNT 1024u
#define RT_ASU_MAX_GEOMS 4u
#define RT_ASU_GUARD_BYTES 256u          /* guard after every update scratch region */
#define RT_ASU_GUARD_WORD 0xa5a5a5a5u

typedef struct rt_asu_blas {
   uint32_t cols, rows, ngeom;
   uint32_t vbase, nverts;                 /* vertices in the shared position arrays */
   uint32_t ibase, ntris;                  /* first index (three per triangle) in the shared index array */
   uint32_t geom_tri[RT_ASU_MAX_GEOMS];    /* first triangle of each geometry, relative to the structure */
   uint32_t geom_ntris[RT_ASU_MAX_GEOMS];
   float tx, ty;                           /* instance translation */
   /* per pose: ox, oy, sx, sy, a, b, c: x = ox + sx u, y = oy + sy v, z = a + b u + c v, u, v in [0, 1] */
   float pose[2][7];
} rt_asu_blas;

typedef struct rt_asu {
   uint32_t count, side, grid_rows;
   rt_asu_blas *b;
   uint32_t nverts, nindices, ntris, ngeoms, min_tris, max_tris;
   float *pos[2];       /* float3 per vertex in structure space: pose A, pose B */
   uint32_t *indices;   /* relative to each structure's first vertex */
   rt_trav_rays rays;   /* check rays */
} rt_asu;

typedef struct rt_asu_check {
   uint32_t rays, checked, hits, expected_hits, mismatches;
   /* CRC-32 of each pose's reference (which checked rays should hit); 0 until checked */
   uint32_t pose_crc[2];
} rt_asu_check;

/* Generates `count` structures. Returns 0, or -1 when count is out of range. */
int rt_asu_build(rt_asu *a, uint32_t count);
void rt_asu_free(rt_asu *a);
/* Compares hit distances `t` (rays.nrays values, -1 = miss) with the analytic surfaces of `pose`. */
void rt_asu_compare(const rt_asu *a, int pose, const float *t, rt_asu_check *c);
/* Add the comparison for one completed pose to the row's totals. */
void rt_asu_check_pose(const rt_asu *a, int pose, const float *t, rt_asu_check *total);
/* Number of 32-bit words in `w` that differ from RT_ASU_GUARD_WORD. */
/* The row's reference CRC: the same for every run of the same parameters. */
uint32_t rt_asu_check_crc(const rt_asu_check *c);
uint32_t rt_asu_guard_errors(const uint32_t *w, size_t nwords);
