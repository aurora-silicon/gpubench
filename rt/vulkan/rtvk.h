// SPDX-License-Identifier: GPL-2.0-only
/* Entry points of the Vulkan rt executor. */
#pragma once
#include "../common/params.h"
#include "vkutil.h"

int rt_vk_scene(vk_ctx *c, const rt_params *p, const rt_run *r);
int rt_vk_asbuild(vk_ctx *c, const rt_params *p, const rt_run *r);
int rt_vk_rays(vk_ctx *c, const rt_params *p, const rt_run *r);
int rt_vk_trav(vk_ctx *c, const rt_params *p, const rt_run *r);
int rt_vk_frame(vk_ctx *c, const rt_params *p, const rt_run *r);
int rt_vk_asupdate(vk_ctx *c, const rt_params *p, const rt_run *r);
int rt_vk_rayflags(vk_ctx *c, const rt_params *p, const rt_run *r);

/* Static scene geometry for rt.rays (scene_vk.c). */
struct scn;
struct rt_scene;
struct scn *rt_vk_static_scene(vk_ctx *c, const rt_params *p);
VkAccelerationStructureKHR rt_vk_static_scene_tlas(struct scn *s);
const struct rt_scene *rt_vk_static_scene_desc(struct scn *s);
double rt_vk_static_scene_build_ms(struct scn *s);
void rt_vk_static_scene_free(struct scn *s);
/* Device addresses of the vertices (rt_vertex) and indices (uint32_t) of the whole scene. */
void rt_vk_static_scene_geometry(struct scn *s, VkDeviceAddress *verts, VkDeviceAddress *indices);

/* Ray-tracing pipeline variant of the reflection pass (trace=pipeline). */
typedef struct rt_vtrace {
   VkPipeline pipe;
   vk_buf sbt;
   VkStridedDeviceAddressRegionKHR rgen, miss, hit, call;
} rt_vtrace;
extern const char *const rt_vtrace_reflect[5], *const rt_vtrace_frame[5], *const rt_vtrace_materials[5];
/* Several closest-hit shaders: the closest-hit module specialized with constant 0 = 0..nhit-1, and a hit
 * record per TLAS instance. Record i uses shader i % nhit and carries `bytes` of data from recs. */
typedef struct rt_vtrace_records {
   uint32_t nhit, count, bytes;
   const void *recs;
} rt_vtrace_records;
#define RT_VTRACE_MAX_HIT 8
/* names: raygen, miss 0, miss 1, closest hit, any hit.
 * check: the census frame's variant with the output check (common/rtcheck.h).
 * records: NULL for one closest-hit shader and one record without data. */
VkResult rt_vtrace_create(rt_vtrace *v, vk_ctx *c, VkPipelineLayout layout, const char *const names[5], int check,
                          const rt_vtrace_records *records);
void rt_vtrace_record(rt_vtrace *v, VkCommandBuffer cb, VkDescriptorSet set, uint32_t w, uint32_t h);
void rt_vtrace_destroy(rt_vtrace *v, vk_ctx *c);
