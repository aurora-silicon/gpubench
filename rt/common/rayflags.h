// SPDX-License-Identifier: GPL-2.0-only
/* rt.rayflags: Vulkan ray-query benchmark isolating hardware ray-flag filtering and compact SCS
 * traversal vs candidate/any-hit fallback (the Cyberpunk 2077 RT workload accelerated by
 * aurora-silicon/mesa#3362).
 *
 * Geometry: `layers` (default 32, multiple of 4, 4..128) overlapping tilted planes spanning
 * x in [-1, 1], y in [0, 1], divided into RT_RF_STRIPS horizontal strips (2 triangles each) and
 * placed across four TLAS instances with translation (0, 0, inst * RT_RF_DZ):
 *   inst 0 (k = 0, 4, 8, ...): back-facing  (opaque, or non-opaque in mixed kinds)
 *   inst 1 (k = 1, 5, 9, ...): front-facing (opaque, or non-opaque in mixed kinds)
 *   inst 2 (k = 2, 6, 10, ...): back-facing  (opaque)
 *   inst 3 (k = 3, 7, 11, ...): front-facing (opaque)
 *
 * Plane k satisfies z_k(x) = RT_RF_Z0 + k * RT_RF_DZ + tilt * (x + 1), with tilt = layers * dz.
 * Because z_min(layers - 1) < z_0(0.05), every hit ray's nearest intersection lies deeper than the
 * minimum Z of every layer's AABB, so closest-hit traversal cannot Z-prune the stack whereas
 * hardware TerminateOnFirstHit stops immediately and hardware facing/opacity culls eliminate
 * culled layers without software candidate round-trips. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define RT_RF_STRIPS 31u
#define RT_RF_TRIS_PER_LAYER (2u * RT_RF_STRIPS)
#define RT_RF_MIN_LAYERS 4u
#define RT_RF_MAX_LAYERS 128u
#define RT_RF_INSTANCES 4u
#define RT_RF_Z0 2.0f
#define RT_RF_DZ 0.125f

/* SPIR-V / Vulkan ray flags (matches GL_EXT_ray_query gl_RayFlags*EXT). */
#define RT_RF_FLAG_OPAQUE          0x001u
#define RT_RF_FLAG_NO_OPAQUE       0x002u
#define RT_RF_FLAG_TERMINATE_FIRST 0x004u
#define RT_RF_FLAG_SKIP_CHS        0x008u
#define RT_RF_FLAG_CULL_BACK       0x010u
#define RT_RF_FLAG_CULL_FRONT      0x020u
#define RT_RF_FLAG_CULL_OPAQUE     0x040u
#define RT_RF_FLAG_CULL_NO_OPAQUE  0x080u
#define RT_RF_FLAG_SKIP_TRIANGLES  0x100u
#define RT_RF_FLAG_SKIP_AABBS      0x200u

enum rt_rayflags_kind {
   RT_RF_OPAQUE_FIRST_CULL_BACK = 0,
   RT_RF_OPAQUE_CULL_BACK,
   RT_RF_OPAQUE_CULL_FRONT,
   RT_RF_OPAQUE_FIRST,
   RT_RF_CULL_NO_OPAQUE_CULL_BACK,
   RT_RF_DYNAMIC_FLAGS,
   RT_RF_OPAQUE_NONE,
   RT_RF_ANYHIT_FALLBACK,
   RT_RF_KIND_COUNT
};

typedef struct rt_rayflags_spec {
   int kind;
   const char *name;
   uint32_t ray_flags;       /* static flags (or dynamic runtime push-constant flags) */
   int dynamic_flags;        /* 1: runtime per-lane facing cull + push-constant TerminateOnFirstHit */
   int anyhit;               /* 1: explicit candidate/any-hit shader (304 B/thread candidate SCS) */
   int mixed_opacity;        /* 1: instances 0,1 non-opaque, instances 2,3 opaque */
   int terminate_first;      /* 1: any unculled layer along ray is a valid hit */
   int compact_scs_eligible; /* 1: qualifies for Gen1 88 B/thread compact Profile 1 SCS */
} rt_rayflags_spec;

typedef struct rt_rayflags_pc {
   uint32_t nrays;
   uint32_t nhit;
   uint32_t width;
   uint32_t tris_per_layer;
   float tmax;
   uint32_t ray_flags;
   uint32_t pad0;
   uint32_t pad1;
} rt_rayflags_pc; /* 32 bytes, matches rayflags.comp and rayflags_anyhit.comp */

typedef struct rt_rayflags_check {
   uint32_t rays;
   uint32_t checked;
   uint32_t hits;
   uint32_t expected_hits;
   uint32_t mismatches;
   uint32_t crc;
} rt_rayflags_check;

/* Looks up a kind by name. Returns NULL if unknown. */
const rt_rayflags_spec *rt_rayflags_find(const char *name);

/* Validates layers (4..128, multiple of 4) and rays (>= 1). Returns 0 on success. */
int rt_rayflags_validate(uint32_t layers, uint32_t rays);

/* Fills push constants for `spec`, `layers`, `rays`. */
void rt_rayflags_init_pc(const rt_rayflags_spec *spec, uint32_t layers, uint32_t rays, rt_rayflags_pc *pc);

/* Generates non-indexed float3 triangle positions for one BLAS holding (layers / 4) layers spaced
 * by 4 * RT_RF_DZ, with `front_facing` = 1 (CW viewed along +z) or 0 (CCW viewed along +z).
 * Caller frees *pos. Returns 0 on success. */
int rt_rayflags_gen_blas(uint32_t layers, int front_facing, float **pos, uint32_t *ntris);

/* Verifies GPU hit distances `t` (pc->nrays floats, -1.0f = miss) against the analytic scene. */
void rt_rayflags_verify(const rt_rayflags_spec *spec, uint32_t layers, const rt_rayflags_pc *pc, const float *t,
                        rt_rayflags_check *out);
