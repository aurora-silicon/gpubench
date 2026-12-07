// SPDX-License-Identifier: GPL-2.0-only
/* rt.asupdate on Vulkan: `count` small updatable BLAS (common/asupdate.h) updated in place every
 * frame, then a TLAS rebuilt over one instance per BLAS.
 *   place=packed    every BLAS, its update scratch and a guard follow each other in one buffer, the
 *                   BLAS at 256-byte aligned addresses that are never 1 KiB aligned. vkd3d-proton
 *                   places D3D12 structures and scratch this way, and TLAS instances hold the
 *                   addresses vkGetAccelerationStructureDeviceAddressKHR returns.
 *   place=separate  one buffer per BLAS, the update scratch regions (and guards) in one buffer.
 *   batch=1         every update in one vkCmdBuildAccelerationStructuresKHR call; batch=0: one each.
 *   op=build        build every BLAS anew instead (PREFER_FAST_TRACE | ALLOW_COMPACTION, its own scratch
 *                   region), each followed by its compacted-size query: a barrier, the property written
 *                   to a query and the query copied to a buffer, the post-build info vkd3d-proton
 *                   records after each new D3D12 structure (GTA V Enhanced builds its new BLAS one call
 *                   each, ~20 a frame). With batch=1 one call builds them all and one query covers them.
 * Per frame: copy the frame's pose (A on even frames, B on odd) into the live vertex buffer, update
 * every BLAS, rebuild the TLAS. The timed pass stamps the update call(s) and the TLAS build.
 * Check the last submitted pose and the next two transitions by tracing the current TLAS and
 * reading the scratch guards after each. */
#include "../common/asupdate.h"
#include "../common/result.h"
#include "../common/util.h"
#include "rtvk.h"
#include "vkstream.h"
#include <stdlib.h>
#include <string.h>

#define ST_AS VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
#define AS_RW (VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR)
#define NTS 3 /* stamps per frame: update start, update end, TLAS end */

typedef struct asu {
   vk_ctx *c;
   const rt_params *p;
   rt_asu g;
   int packed;
   uint32_t depth;
   vk_buf pose[2], live, ibuf, heap, scratch, inst, tlas_buf, tlas_scr, out, guards;
   vk_buf *blas_buf;                                /* place=separate */
   VkAccelerationStructureKHR *blas, tlas;
   VkAccelerationStructureBuildSizesInfoKHR *sz, tsz;
   VkDeviceSize *scr_off, *guard_off;               /* in `owner` */
   vk_buf *owner;                                   /* heap (packed) or scratch (separate) */
   VkAccelerationStructureGeometryKHR *geoms;       /* every BLAS's geometries, flat */
   VkAccelerationStructureBuildRangeInfoKHR *ranges;
   VkAccelerationStructureBuildGeometryInfoKHR *infos;
   const VkAccelerationStructureBuildRangeInfoKHR **rps;
   uint32_t *gfirst;                                /* first geometry of each BLAS in geoms */
   VkAccelerationStructureGeometryKHR tgeom;
   VkAccelerationStructureBuildRangeInfoKHR trange;
   VkQueryPool qp;
   int build_op;                                    /* op=build */
   VkBuildAccelerationStructureFlagsKHR blas_flags;
   VkQueryPool cq;                                  /* op=build: compacted sizes, count per slot */
   vk_buf csize;                                    /* op=build: the copied sizes, count per slot */
   uint32_t csize_bad;
   uint64_t ts_mask;
   double ts_ns;
   rt_vec upd_us, tlas_us, gpu_us;
   VkDeviceSize as_bytes, upd_scr_bytes, build_scr_bytes, layout_bytes;
   uint32_t addr_1k;                                /* BLAS addresses that are 1 KiB aligned */
   VkDescriptorSetLayout dsl;
   VkPipelineLayout pl;
   VkPipeline pipe;
   VkDescriptorPool dp;
   VkDescriptorSet set;
} asu;

static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) / a * a; }

/* Offset in `b` of the first address at or after b->addr + off that is a multiple of `al`. */
static VkDeviceSize align_addr(const vk_buf *b, VkDeviceSize off, VkDeviceSize al)
{
   return align_up(b->addr + off, al) - b->addr;
}

static VkDeviceSize scratch_align(const asu *m)
{
   VkDeviceSize al = m->c->asprops.minAccelerationStructureScratchOffsetAlignment;
   return al ? al : 256;
}

static VkDeviceSize scr_size(const asu *m, uint32_t i)
{
   return m->build_op ? m->sz[i].buildScratchSize : m->sz[i].updateScratchSize;
}

/* op=build: the compacted sizes of BLAS first..first+count-1, queried into slot `slot`'s queries and
 * copied to its part of `csize`. */
static void record_sizes(asu *m, VkCommandBuffer cb, uint32_t slot, uint32_t first, uint32_t count)
{
   const uint32_t q = slot * m->g.count + first;
   vk_barrier(cb, ST_AS, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
              ST_AS | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   m->c->CmdWriteASProps(cb, count, &m->blas[first], VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, m->cq, q);
   vkCmdCopyQueryPoolResults(cb, m->cq, q, count, m->csize.buf, (VkDeviceSize)q * 8, 8,
                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   vk_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ST_AS, 0);
}

/* The frame's work on every BLAS (`frame`: update, or with op=build a new build, on the frame
 * scratch regions) or the initial build (scratch at `build_scr`). */
static void record_blas(asu *m, VkCommandBuffer cb, int frame, const vk_buf *build_scr,
                        const VkDeviceSize *build_off, uint32_t slot)
{
   const int update = frame && !m->build_op;
   for (uint32_t i = 0; i < m->g.count; i++) {
      m->infos[i] = (VkAccelerationStructureBuildGeometryInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .flags = m->blas_flags,
         .mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         .srcAccelerationStructure = update ? m->blas[i] : VK_NULL_HANDLE,
         .dstAccelerationStructure = m->blas[i],
         .geometryCount = m->g.b[i].ngeom,
         .pGeometries = &m->geoms[m->gfirst[i]],
         .scratchData.deviceAddress = frame ? m->owner->addr + m->scr_off[i] : build_scr->addr + build_off[i]};
      m->rps[i] = &m->ranges[m->gfirst[i]];
   }
   const int sizes = frame && m->build_op;
   if (m->p->batch || !frame) {
      m->c->CmdBuildAS(cb, m->g.count, m->infos, m->rps);
      if (sizes) record_sizes(m, cb, slot, 0, m->g.count);
   } else {
      for (uint32_t i = 0; i < m->g.count; i++) {
         m->c->CmdBuildAS(cb, 1, &m->infos[i], &m->rps[i]);
         if (sizes) record_sizes(m, cb, slot, i, 1);
      }
   }
}

static void record_tlas(asu *m, VkCommandBuffer cb)
{
   VkAccelerationStructureBuildGeometryInfoKHR bi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = m->tlas,
      .geometryCount = 1,
      .pGeometries = &m->tgeom,
      .scratchData.deviceAddress = m->tlas_scr.addr + align_addr(&m->tlas_scr, 0, scratch_align(m))};
   const VkAccelerationStructureBuildRangeInfoKHR *rp = &m->trange;
   m->c->CmdBuildAS(cb, 1, &bi, &rp);
}

/* One frame in `pose` in stream slot `slot`. stamps: write its NTS timestamps. */
static void record_frame(asu *m, VkCommandBuffer cb, int pose, uint32_t slot, int stamps)
{
   const uint32_t q0 = slot * NTS;
   if (m->build_op) vkCmdResetQueryPool(cb, m->cq, slot * m->g.count, m->g.count);
   /* The previous frame (or check trace) read the live vertices, wrote the structures and the
    * scratch, and read the TLAS. */
   vk_barrier(cb, ST_AS | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
              VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT,
              ST_AS | VK_PIPELINE_STAGE_2_COPY_BIT, AS_RW | VK_ACCESS_2_TRANSFER_WRITE_BIT);
   VkBufferCopy cp = {0, 0, (VkDeviceSize)m->g.nverts * 12};
   vkCmdCopyBuffer(cb, m->pose[pose].buf, m->live.buf, 1, &cp);
   vk_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ST_AS, VK_ACCESS_2_SHADER_READ_BIT);
   if (stamps) {
      vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m->qp, q0);
      /* A timestamp waits for earlier work. Order the following build after the sample too. */
      vk_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, ST_AS, 0);
   }
   record_blas(m, cb, 1, NULL, NULL, slot);
   if (stamps) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m->qp, q0 + 1);
   vk_barrier(cb, stamps ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : ST_AS,
              VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, ST_AS, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   record_tlas(m, cb);
   if (stamps) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m->qp, q0 + 2);
}

static VkResult record(void *user, uint32_t slot, uint64_t k, VkCommandBuffer cb, int timed)
{
   asu *m = user;
   record_frame(m, cb, (int)(k & 1), slot, timed && m->ts_mask);
   return VK_SUCCESS;
}

static void complete(void *user, uint32_t slot, uint64_t k, int timed)
{
   (void)k;
   asu *m = user;
   if (m->build_op) {
      /* every new structure's compacted size, as copied by its query */
      const uint64_t *s = (const uint64_t *)m->csize.map + (size_t)slot * m->g.count;
      for (uint32_t i = 0; i < m->g.count; i++)
         if (s[i] == 0 || s[i] > m->sz[i].accelerationStructureSize) m->csize_bad++;
   }
   if (!timed || !m->ts_mask) return;
   uint64_t ts[NTS];
   if (vkGetQueryPoolResults(m->c->dev, m->qp, slot * NTS, NTS, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) ==
       VK_SUCCESS) {
      rt_vec_push(&m->upd_us, (double)((ts[1] - ts[0]) & m->ts_mask) * m->ts_ns / 1e3);
      rt_vec_push(&m->tlas_us, (double)((ts[2] - ts[1]) & m->ts_mask) * m->ts_ns / 1e3);
      rt_vec_push(&m->gpu_us, (double)((ts[2] - ts[0]) & m->ts_mask) * m->ts_ns / 1e3);
   }
   vkResetQueryPool(m->c->dev, m->qp, slot * NTS, NTS);
}

static VkResult as_create(asu *m, const vk_buf *buf, VkDeviceSize off, VkDeviceSize size,
                          VkAccelerationStructureTypeKHR type, VkAccelerationStructureKHR *as)
{
   VkAccelerationStructureCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                                              .buffer = buf->buf,
                                              .offset = off,
                                              .size = size,
                                              .type = type};
   return m->c->CreateAS(m->c->dev, &ci, NULL, as);
}

static VkDeviceAddress as_address(asu *m, VkAccelerationStructureKHR as)
{
   VkAccelerationStructureDeviceAddressInfoKHR ai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = as};
   return m->c->GetASAddress(m->c->dev, &ai);
}

/* Places every BLAS (packed) and every update scratch region and guard. */
static VkResult layout(asu *m)
{
   vk_ctx *c = m->c;
   const uint32_t n = m->g.count;
   const VkDeviceSize sal = scratch_align(m), guard = RT_ASU_GUARD_BYTES;
   const VkBufferUsageFlags scr_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   VkDeviceSize bound = 1024;
   for (uint32_t i = 0; i < n; i++)
      bound += scr_size(m, i) + sal + guard + 4 + (m->packed ? m->sz[i].accelerationStructureSize + 1024 : 0);
   if (m->packed) {
      VKC(vk_buf_create(c, &m->heap, bound, scr_use | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, 0));
      m->owner = &m->heap;
   } else {
      VKC(vk_buf_create(c, &m->scratch, bound, scr_use, 0));
      m->owner = &m->scratch;
      m->blas_buf = calloc(n, sizeof(vk_buf));
   }
   VkDeviceSize cur = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (m->packed) {
         /* 256-byte aligned in the buffer (the API's rule), never at a 1 KiB aligned address */
         VkDeviceSize off = align_up(cur, 256);
         if ((m->heap.addr + off) % 1024 == 0) off += 256 * (1 + i % 3);
         VKC(as_create(m, &m->heap, off, m->sz[i].accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                       &m->blas[i]));
         cur = off + m->sz[i].accelerationStructureSize;
      } else {
         VKC(vk_buf_create(c, &m->blas_buf[i], m->sz[i].accelerationStructureSize,
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0));
         VKC(as_create(m, &m->blas_buf[i], 0, m->sz[i].accelerationStructureSize,
                       VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, &m->blas[i]));
      }
      m->scr_off[i] = align_addr(m->owner, cur, sal);
      m->guard_off[i] = align_up(m->scr_off[i] + scr_size(m, i), 4);
      cur = m->guard_off[i] + guard;
      if (as_address(m, m->blas[i]) % 1024 == 0) m->addr_1k++;
   }
   if (cur > bound) {
      fprintf(stderr, "rt.asupdate: layout overflow (%llu > %llu)\n", (unsigned long long)cur, (unsigned long long)bound);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   m->layout_bytes = cur;
   return VK_SUCCESS;
}

/* The trav.comp pipeline and its descriptor set (TLAS, hit distances). */
static VkResult check_pipeline(asu *m)
{
   vk_ctx *c = m->c;
   VkDescriptorSetLayoutBinding b[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
   VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .bindingCount = 2, .pBindings = b};
   VKC(vkCreateDescriptorSetLayout(c->dev, &dci, NULL, &m->dsl));
   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rt_trav_rays)};
   VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .setLayoutCount = 1, .pSetLayouts = &m->dsl,
                                     .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   VKC(vkCreatePipelineLayout(c->dev, &pli, NULL, &m->pl));
   const vk_spv *x = vk_find_spv("trav.comp");
   VkShaderModule mod;
   VKC(vk_shader(c, x->code, x->size, &mod));
   VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                     .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                               .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
                                     .layout = m->pl};
   VkResult vr = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &ci, NULL, &m->pipe);
   vkDestroyShaderModule(c->dev, mod, NULL);
   VKC(vr);
   VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                     .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ps};
   VKC(vkCreateDescriptorPool(c->dev, &pci, NULL, &m->dp));
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                     .descriptorPool = m->dp, .descriptorSetCount = 1, .pSetLayouts = &m->dsl};
   VKC(vkAllocateDescriptorSets(c->dev, &ai, &m->set));
   VKC(vk_buf_create(c, &m->out, (VkDeviceSize)m->g.rays.nrays * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1));
   VkWriteDescriptorSetAccelerationStructureKHR wa = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1, .pAccelerationStructures = &m->tlas};
   VkDescriptorBufferInfo bo = {m->out.buf, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet w[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &wa, .dstSet = m->set, .dstBinding = 0,
       .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = m->set, .dstBinding = 1,
       .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bo}};
   vkUpdateDescriptorSets(c->dev, 2, w, 0, NULL);
   return VK_SUCCESS;
}

static VkResult setup(asu *m)
{
   vk_ctx *c = m->c;
   const rt_params *p = m->p;
   if (rt_asu_build(&m->g, p->count)) return VK_ERROR_INITIALIZATION_FAILED;
   const uint32_t n = m->g.count;
   m->blas_flags = m->build_op ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                    VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR
                               : VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   const VkBufferUsageFlags geo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                  VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   const VkDeviceSize vbytes = (VkDeviceSize)m->g.nverts * 12;
   for (int i = 0; i < 2; i++) {
      VKC(vk_buf_create(c, &m->pose[i], vbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1));
      memcpy(m->pose[i].map, m->g.pos[i], vbytes);
   }
   VKC(vk_buf_create(c, &m->live, vbytes, geo | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0));
   VKC(vk_buf_create(c, &m->ibuf, (VkDeviceSize)m->g.nindices * 4, geo, 1));
   memcpy(m->ibuf.map, m->g.indices, (size_t)m->g.nindices * 4);

   m->blas = calloc(n, sizeof(*m->blas));
   m->sz = calloc(n, sizeof(*m->sz));
   m->scr_off = calloc(n, sizeof(*m->scr_off));
   m->guard_off = calloc(n, sizeof(*m->guard_off));
   m->gfirst = calloc(n, sizeof(*m->gfirst));
   m->infos = calloc(n, sizeof(*m->infos));
   m->rps = calloc(n, sizeof(*m->rps));
   m->geoms = calloc(m->g.ngeoms, sizeof(*m->geoms));
   m->ranges = calloc(m->g.ngeoms, sizeof(*m->ranges));
   uint32_t gi = 0;
   for (uint32_t i = 0; i < n; i++) {
      const rt_asu_blas *b = &m->g.b[i];
      m->gfirst[i] = gi;
      uint32_t maxp[RT_ASU_MAX_GEOMS];
      for (uint32_t g = 0; g < b->ngeom; g++, gi++) {
         m->geoms[gi] = (VkAccelerationStructureGeometryKHR){
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
            .geometry.triangles = {
               .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
               .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
               .vertexData.deviceAddress = m->live.addr + (VkDeviceAddress)b->vbase * 12,
               .vertexStride = 12,
               .maxVertex = b->nverts - 1,
               .indexType = VK_INDEX_TYPE_UINT32,
               .indexData.deviceAddress = m->ibuf.addr + ((VkDeviceAddress)b->ibase + (VkDeviceAddress)b->geom_tri[g] * 3) * 4}};
         m->ranges[gi] = (VkAccelerationStructureBuildRangeInfoKHR){.primitiveCount = b->geom_ntris[g]};
         maxp[g] = b->geom_ntris[g];
      }
      VkAccelerationStructureBuildGeometryInfoKHR bi = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .flags = m->blas_flags,
         .geometryCount = b->ngeom,
         .pGeometries = &m->geoms[m->gfirst[i]]};
      m->sz[i] = (VkAccelerationStructureBuildSizesInfoKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
      c->GetASBuildSizes(c->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, maxp, &m->sz[i]);
      m->as_bytes += m->sz[i].accelerationStructureSize;
      m->upd_scr_bytes += m->sz[i].updateScratchSize;
      m->build_scr_bytes += m->sz[i].buildScratchSize;
   }
   VKC(layout(m));

   /* TLAS over one instance per BLAS, referenced by the BLAS's device address */
   VKC(vk_buf_create(c, &m->inst, (VkDeviceSize)n * sizeof(VkAccelerationStructureInstanceKHR),
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, 1));
   VkAccelerationStructureInstanceKHR *in = m->inst.map;
   for (uint32_t i = 0; i < n; i++) {
      memset(&in[i], 0, sizeof(in[i]));
      in[i].transform.matrix[0][0] = in[i].transform.matrix[1][1] = in[i].transform.matrix[2][2] = 1.0f;
      in[i].transform.matrix[0][3] = m->g.b[i].tx;
      in[i].transform.matrix[1][3] = m->g.b[i].ty;
      in[i].instanceCustomIndex = i;
      /* Keep the setup TLAS invisible so it cannot pass as either measured pose. */
      in[i].mask = 0;
      in[i].accelerationStructureReference = as_address(m, m->blas[i]);
   }
   m->tgeom = (VkAccelerationStructureGeometryKHR){
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                             .data.deviceAddress = m->inst.addr}};
   m->trange.primitiveCount = n;
   VkAccelerationStructureBuildGeometryInfoKHR ti = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .geometryCount = 1,
      .pGeometries = &m->tgeom};
   m->tsz = (VkAccelerationStructureBuildSizesInfoKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
   c->GetASBuildSizes(c->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &ti, &n, &m->tsz);
   VKC(vk_buf_create(c, &m->tlas_buf, m->tsz.accelerationStructureSize,
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0));
   VKC(as_create(m, &m->tlas_buf, 0, m->tsz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &m->tlas));
   VKC(vk_buf_create(c, &m->tlas_scr, m->tsz.buildScratchSize + scratch_align(m),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0));

   /* guards, pose A, initial builds (their own scratch), TLAS */
   vk_buf bscr;
   VkDeviceSize *boff = calloc(n, sizeof(*boff)), bcur = 0;
   for (uint32_t i = 0; i < n; i++) {
      boff[i] = align_up(bcur, scratch_align(m));
      bcur = boff[i] + m->sz[i].buildScratchSize;
   }
   VkResult vr = vk_buf_create(c, &bscr, bcur + scratch_align(m),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0);
   if (vr != VK_SUCCESS) {
      free(boff);
      return vr;
   }
   VkDeviceSize shift = align_addr(&bscr, 0, scratch_align(m));
   for (uint32_t i = 0; i < n; i++) boff[i] += shift;
   VkCommandBuffer cb;
   vr = vk_oneshot_begin(c, &cb);
   if (vr == VK_SUCCESS) {
      for (uint32_t i = 0; i < n; i++)
         vkCmdFillBuffer(cb, m->owner->buf, m->guard_off[i], RT_ASU_GUARD_BYTES, RT_ASU_GUARD_WORD);
      VkBufferCopy cp = {0, 0, vbytes};
      vkCmdCopyBuffer(cb, m->pose[0].buf, m->live.buf, 1, &cp);
      vk_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 ST_AS | VK_PIPELINE_STAGE_2_COPY_BIT, AS_RW | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
      record_blas(m, cb, 0, &bscr, boff, 0);
      vk_barrier(cb, ST_AS, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, ST_AS, AS_RW);
      record_tlas(m, cb);
      vr = vk_oneshot_end(c, cb);
   }
   vk_buf_destroy(c, &bscr);
   free(boff);
   VKC(vr);
   for (uint32_t i = 0; i < n; i++) in[i].mask = 0xff;
   VKC(vk_buf_create(c, &m->guards, (VkDeviceSize)n * RT_ASU_GUARD_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1));
   VKC(check_pipeline(m));
   if (m->build_op) {
      VkQueryPoolCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                  .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                  .queryCount = m->depth * n};
      VKC(vkCreateQueryPool(c->dev, &ci, NULL, &m->cq));
      VKC(vk_buf_create(c, &m->csize, (VkDeviceSize)m->depth * n * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1));
   }
   if (!m->ts_mask) return VK_SUCCESS;
   VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                               .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = m->depth * NTS};
   VKC(vkCreateQueryPool(c->dev, &qi, NULL, &m->qp));
   vkResetQueryPool(c->dev, m->qp, 0, m->depth * NTS);
   return VK_SUCCESS;
}

/* Trace the completed frame before submitting any more updates. */
static VkResult check(asu *m, int pose, rt_asu_check *chk, uint32_t *guard_bad)
{
   vk_ctx *c = m->c;
   VkCommandBuffer cb;
   memset(m->out.map, 0xff, (size_t)m->g.rays.nrays * sizeof(float));
   VKC(vk_oneshot_begin(c, &cb));
   vk_barrier(cb, ST_AS, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
              VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_TRANSFER_READ_BIT);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl, 0, 1, &m->set, 0, NULL);
   vkCmdPushConstants(cb, m->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(m->g.rays), &m->g.rays);
   vkCmdDispatch(cb, (m->g.rays.nrays + 63) / 64, 1, 1);
   VkBufferCopy *rg = calloc(m->g.count, sizeof(*rg));
   for (uint32_t i = 0; i < m->g.count; i++)
      rg[i] = (VkBufferCopy){m->guard_off[i], (VkDeviceSize)i * RT_ASU_GUARD_BYTES, RT_ASU_GUARD_BYTES};
   vkCmdCopyBuffer(cb, m->owner->buf, m->guards.buf, m->g.count, rg);
   free(rg);
   vk_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
              VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
              VK_ACCESS_2_HOST_READ_BIT);
   VKC(vk_oneshot_end(c, cb));
   rt_asu_check_pose(&m->g, pose, m->out.map, chk);
   uint32_t changed = rt_asu_guard_errors(m->guards.map, (size_t)m->g.count * RT_ASU_GUARD_BYTES / 4);
   if (changed > *guard_bad) *guard_bad = changed;
   return VK_SUCCESS;
}

static void teardown(asu *m)
{
   vk_ctx *c = m->c;
   vkDeviceWaitIdle(c->dev);
   for (uint32_t i = 0; m->blas && i < m->g.count; i++) {
      if (m->blas[i]) c->DestroyAS(c->dev, m->blas[i], NULL);
      if (m->blas_buf) vk_buf_destroy(c, &m->blas_buf[i]);
   }
   if (m->tlas) c->DestroyAS(c->dev, m->tlas, NULL);
   vk_buf *bufs[] = {&m->pose[0], &m->pose[1], &m->live, &m->ibuf, &m->heap, &m->scratch, &m->inst,
                     &m->tlas_buf, &m->tlas_scr, &m->out, &m->guards, &m->csize};
   for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) vk_buf_destroy(c, bufs[i]);
   if (m->pipe) vkDestroyPipeline(c->dev, m->pipe, NULL);
   if (m->pl) vkDestroyPipelineLayout(c->dev, m->pl, NULL);
   if (m->dsl) vkDestroyDescriptorSetLayout(c->dev, m->dsl, NULL);
   if (m->dp) vkDestroyDescriptorPool(c->dev, m->dp, NULL);
   if (m->qp) vkDestroyQueryPool(c->dev, m->qp, NULL);
   if (m->cq) vkDestroyQueryPool(c->dev, m->cq, NULL);
   free(m->blas_buf); free(m->blas); free(m->sz); free(m->scr_off); free(m->guard_off); free(m->gfirst);
   free(m->infos); free((void *)m->rps); free(m->geoms); free(m->ranges);
   rt_vec_free(&m->upd_us); rt_vec_free(&m->tlas_us); rt_vec_free(&m->gpu_us);
   rt_asu_free(&m->g);
}

static int run_one(vk_ctx *c, const rt_params *p, const rt_run *r, uint32_t depth)
{
   asu m;
   memset(&m, 0, sizeof(m));
   m.c = c;
   m.p = p;
   m.packed = !strcmp(p->place, "packed");
   m.build_op = !strcmp(p->op, "build");
   if (depth > VK_STREAM_MAX) depth = VK_STREAM_MAX;
   m.depth = depth;
   if (r->timestamps && c->timestamp_valid_bits && c->props.limits.timestampPeriod > 0)
      m.ts_mask = UINT64_MAX >> (64 - c->timestamp_valid_bits);
   m.ts_ns = c->props.limits.timestampPeriod;
   uint64_t t0 = rt_now_ns();
   VkResult vr = setup(&m);
   if (vr != VK_SUCCESS) {
      char e[96];
      snprintf(e, sizeof(e), "setup failed (Vulkan error %d)", vr);
      rt_result_fail(RT_TEST_ASUPDATE, p, r, depth, e);
      teardown(&m);
      return -1;
   }
   vk_stream st;
   vk_stream_ops ops = {&m, record, complete};
   vr = vk_stream_init(&st, c, depth, ops);
   vk_stream_stats un = {0}, tm = {0};
   if (vr == VK_SUCCESS) vr = vk_stream_phase(&st, 0, r->warmup_ms, 0, 0, NULL);
   if (vr == VK_SUCCESS) vr = vk_stream_phase(&st, r->runs, r->run_ms, r->frames, 0, &un);
   if (vr == VK_SUCCESS && m.ts_mask) vr = vk_stream_phase(&st, 3, r->run_ms, r->frames, 1, &tm);
   rt_asu_check chk = {0};
   uint32_t guard_bad = 0;
   for (int sample = 0; sample < 3 && vr == VK_SUCCESS; sample++) {
      if (sample) vr = vk_stream_submit(&st, 0);
      if (vr == VK_SUCCESS) vr = vk_stream_drain(&st);
      if (vr == VK_SUCCESS) vr = check(&m, st.done & 1, &chk, &guard_bad);
   }
   vk_stream_destroy(&st);
   if (vr != VK_SUCCESS) {
      char e[96];
      snprintf(e, sizeof(e), "Vulkan error %d during the run", vr);
      rt_result_fail(RT_TEST_ASUPDATE, p, r, depth, e);
      teardown(&m);
      vk_stream_stats_free(&un);
      vk_stream_stats_free(&tm);
      return -1;
   }
   int valid = chk.mismatches == 0 && guard_bad == 0 && m.csize_bad == 0 && chk.checked > chk.rays / 2;
   rt_json j;
   rt_result_begin(&j, RT_TEST_ASUPDATE, p, r->mode, depth);
   rt_json_str(&j, "status", valid ? "ok" : "fail");
   if (!valid) rt_json_str(&j, "error", "check rays, scratch guards or compacted sizes do not match");
   rt_result_windows(&j, r);
   int stamped = m.upd_us.n != 0;
   rt_json_str(&j, "primary", stamped ? "gpu_update_us" : "us_per_submit");
   rt_json_obj(&j, "metrics");
   rt_vec ups = {0}, ups_t = {0}, rate = {0};
   for (size_t i = 0; i < un.rate.n; i++) rt_vec_push(&ups, 1e6 / un.rate.v[i]);
   for (size_t i = 0; i < tm.rate.n; i++) rt_vec_push(&ups_t, 1e6 / tm.rate.v[i]);
   for (size_t i = 0; i < m.upd_us.n; i++)
      if (m.upd_us.v[i] > 0) rt_vec_push(&rate, (double)m.g.ntris / m.upd_us.v[i]);
   rt_metric(&j, "us_per_submit", "us", "lower", ups.v, ups.n, 1);
   rt_metric(&j, "gpu_update_us", "us", "lower", m.upd_us.v, m.upd_us.n, 0);
   rt_metric(&j, "gpu_tlas_us", "us", "lower", m.tlas_us.v, m.tlas_us.n, 0);
   rt_metric(&j, "gpu_us", "us", "lower", m.gpu_us.v, m.gpu_us.n, 0);
   rt_metric(&j, "mtri_s", "Mtri/s", "higher", rate.v, rate.n, 0);
   rt_metric(&j, "latency_us", "us", "lower", un.latency_us.v, un.latency_us.n, 0);
   rt_metric(&j, "record_cpu_us", "us", "lower", un.record_us.v, un.record_us.n, 0);
   rt_metric(&j, "submit_cpu_us", "us", "lower", un.submit_us.v, un.submit_us.n, 0);
   rt_metric(&j, "us_per_submit_timed", "us", "lower", ups_t.v, ups_t.n, 1);
   rt_json_end(&j);
   rt_vec_free(&ups);
   rt_vec_free(&ups_t);
   rt_vec_free(&rate);
   rt_json_obj(&j, "counts");
   rt_json_int(&j, "submits", (int64_t)un.completions);
   rt_json_int(&j, "submits_timed", (int64_t)tm.completions);
   rt_json_end(&j);
   rt_json_obj(&j, "check");
   rt_json_int(&j, "rays", chk.rays);
   rt_json_int(&j, "checked", chk.checked);
   rt_json_int(&j, "hits", chk.hits);
   rt_json_int(&j, "expected_hits", chk.expected_hits);
   rt_json_int(&j, "mismatches", chk.mismatches);
   rt_json_int(&j, "guard_words_changed", guard_bad);
   if (m.build_op) rt_json_int(&j, "compacted_size_errors", m.csize_bad);
   char crc_hex[9];
   snprintf(crc_hex, sizeof(crc_hex), "%08x", rt_asu_check_crc(&chk));
   rt_json_str(&j, "crc", crc_hex);
   rt_json_bool(&j, "valid", valid);
   rt_json_end(&j);
   rt_json_obj(&j, "info");
   rt_json_str(&j, "api", "vulkan");
   rt_json_str(&j, "device", c->props.deviceName);
   rt_json_str(&j, "driver", c->driver.driverInfo);
   rt_json_int(&j, "blas", m.g.count);
   rt_json_int(&j, "geometries", m.g.ngeoms);
   rt_json_int(&j, "triangles", m.g.ntris);
   rt_json_int(&j, "min_blas_tris", m.g.min_tris);
   rt_json_int(&j, "max_blas_tris", m.g.max_tris);
   rt_json_int(&j, "as_bytes", (int64_t)m.as_bytes);
   rt_json_int(&j, "update_scratch_bytes", (int64_t)m.upd_scr_bytes);
   rt_json_int(&j, "build_scratch_bytes", (int64_t)m.build_scr_bytes);
   rt_json_int(&j, "layout_bytes", (int64_t)m.layout_bytes);
   rt_json_int(&j, "blas_1k_aligned", m.addr_1k);
   rt_json_int(&j, "tlas_bytes", (int64_t)m.tsz.accelerationStructureSize);
   rt_json_end(&j);
   rt_json_num(&j, "elapsed_s", (rt_now_ns() - t0) / 1e9);
   rt_result_print(&j);
   teardown(&m);
   vk_stream_stats_free(&un);
   vk_stream_stats_free(&tm);
   return 0;
}

int rt_vk_asupdate(vk_ctx *c, const rt_params *p, const rt_run *r)
{
   if (strcmp(r->mode, "queue")) {
      for (uint32_t d = 0; d < r->ndepths; d++)
         rt_result_skip(RT_TEST_ASUPDATE, p, r, r->depths[d], "rt.asupdate runs only in mode=queue");
      return 0;
   }
   if (!c->has_as || !c->has_rq) {
      for (uint32_t d = 0; d < r->ndepths; d++)
         rt_result_skip(RT_TEST_ASUPDATE, p, r, r->depths[d], "device lacks VK_KHR_acceleration_structure/ray_query");
      return 0;
   }
   if (strcmp(p->place, "packed") && strcmp(p->place, "separate")) {
      rt_result_fail_depths(RT_TEST_ASUPDATE, p, r, "place must be packed or separate");
      return 0;
   }
   if (strcmp(p->op, "refit") && strcmp(p->op, "build")) {
      rt_result_fail_depths(RT_TEST_ASUPDATE, p, r, "op must be refit or build");
      return 0;
   }
   if (p->count < 1 || p->count > RT_ASU_MAX_COUNT) {
      rt_result_fail_depths(RT_TEST_ASUPDATE, p, r, "count must be 1..1024");
      return 0;
   }
   for (uint32_t d = 0; d < r->ndepths; d++)
      if (run_one(c, p, r, r->depths[d])) break;
   return 0;
}
