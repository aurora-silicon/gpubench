// SPDX-License-Identifier: GPL-2.0-only
/* rt.rayflags on Vulkan: ray-query micro-benchmark isolating hardware ray-flag filtering and
 * compact Profile 1 SCS traversal vs candidate/any-hit fallback (common/rayflags.h). */
#include "../common/rayflags.h"
#include "../common/result.h"
#include "../common/util.h"
#include "rtvk.h"
#include "vkstream.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct rf_ctx {
   vk_ctx *c;
   const rt_params *p;
   const rt_rayflags_spec *spec;
   VkQueryPool qp;
   int ts_ok;
   double ts_ns;
   uint64_t last_end;
   rt_vec gpu_us, gap_us;

   vk_buf vbuf[2];                 /* 0: back-facing, 1: front-facing */
   vk_buf blas_buf[4], tlas_buf, inst_buf;
   VkAccelerationStructureKHR blas[4], tlas;
   uint32_t blas_count, blas_tris, total_tris;
   VkDeviceSize blas_bytes, tlas_bytes;

   VkDescriptorSetLayout dsl;
   VkPipelineLayout pl;
   VkPipeline pipe;
   VkDescriptorPool dp;
   VkDescriptorSet set[VK_STREAM_MAX];
   vk_buf out[VK_STREAM_MAX];
   rt_rayflags_pc pc;
} rf_ctx;

static void ts_begin(rf_ctx *m, VkCommandBuffer cb, uint32_t slot, int timed)
{
   if (timed && m->ts_ok) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m->qp, slot * 2);
}

static void ts_end(rf_ctx *m, VkCommandBuffer cb, uint32_t slot, int timed)
{
   if (timed && m->ts_ok) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m->qp, slot * 2 + 1);
}

static void complete(void *user, uint32_t slot, uint64_t k, int timed)
{
   (void)k;
   rf_ctx *m = user;
   if (!timed || !m->ts_ok) { m->last_end = 0; return; }
   uint64_t ts[2];
   if (vkGetQueryPoolResults(m->c->dev, m->qp, slot * 2, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
      rt_vec_push(&m->gpu_us, (ts[1] - ts[0]) * m->ts_ns / 1e3);
      if (m->last_end && ts[0] > m->last_end) rt_vec_push(&m->gap_us, (ts[0] - m->last_end) * m->ts_ns / 1e3);
      else if (m->last_end) rt_vec_push(&m->gap_us, 0);
      m->last_end = ts[1];
   }
   vkResetQueryPool(m->c->dev, m->qp, slot * 2, 2);
}

static VkResult record_rf(void *user, uint32_t slot, uint64_t k, VkCommandBuffer cb, int timed)
{
   (void)k;
   rf_ctx *m = user;
   ts_begin(m, cb, slot, timed);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl, 0, 1, &m->set[slot], 0, NULL);
   vkCmdPushConstants(cb, m->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(m->pc), &m->pc);
   vkCmdDispatch(cb, (m->pc.nrays + 63u) / 64u, 1, 1);
   ts_end(m, cb, slot, timed);
   return VK_SUCCESS;
}

static VkResult build_as_once(vk_ctx *c, VkAccelerationStructureBuildGeometryInfoKHR *bi, uint32_t count, vk_buf *buf,
                              VkAccelerationStructureKHR *as, VkDeviceSize *bytes)
{
   VkAccelerationStructureBuildSizesInfoKHR bs = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
   c->GetASBuildSizes(c->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, bi, &count, &bs);
   VKC(vk_buf_create(c, buf, bs.accelerationStructureSize,
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                     0));
   VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = buf->buf,
      .size = bs.accelerationStructureSize,
      .type = bi->type};
   VKC(c->CreateAS(c->dev, &ci, NULL, as));
   vk_buf scr = {0};
   VKC(vk_buf_create(c, &scr, bs.buildScratchSize,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0));
   bi->dstAccelerationStructure = *as;
   bi->scratchData.deviceAddress = scr.addr;
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count};
   const VkAccelerationStructureBuildRangeInfoKHR *rp = &range;
   VkCommandBuffer cb;
   VkResult vr = vk_oneshot_begin(c, &cb);
   if (vr == VK_SUCCESS) {
      c->CmdBuildAS(cb, 1, bi, &rp);
      vr = vk_oneshot_end(c, cb);
   }
   vk_buf_destroy(c, &scr);
   if (bytes) *bytes = bs.accelerationStructureSize;
   return vr;
}

static VkResult build_blas(rf_ctx *m, uint32_t slot, int front_facing, int opaque)
{
   uint32_t nverts = m->blas_tris * 3u;
   VkAccelerationStructureGeometryKHR tri = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = m->vbuf[front_facing ? 1 : 0].addr,
         .vertexStride = 12,
         .maxVertex = nverts - 1u,
         .indexType = VK_INDEX_TYPE_NONE_KHR}};
   VkAccelerationStructureBuildGeometryInfoKHR bi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .geometryCount = 1,
      .pGeometries = &tri};
   VkDeviceSize bytes = 0;
   VKC(build_as_once(m->c, &bi, m->blas_tris, &m->blas_buf[slot], &m->blas[slot], &bytes));
   m->blas_bytes += bytes;
   return VK_SUCCESS;
}

static VkResult setup_rf(rf_ctx *m, uint32_t depth)
{
   vk_ctx *c = m->c;
   const rt_params *p = m->p;
   const rt_rayflags_spec *spec = m->spec;
   const VkBufferUsageFlags geo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                  VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

   for (int facing = 0; facing < 2; facing++) {
      float *pos = NULL;
      uint32_t ntris = 0;
      if (rt_rayflags_gen_blas(p->layers, facing, &pos, &ntris)) return VK_ERROR_INITIALIZATION_FAILED;
      m->blas_tris = ntris;
      VkResult vr = vk_buf_create(c, &m->vbuf[facing], (VkDeviceSize)ntris * 3u * 12u, geo, 1);
      if (vr == VK_SUCCESS) memcpy(m->vbuf[facing].map, pos, (size_t)ntris * 3u * 12u);
      free(pos);
      if (vr != VK_SUCCESS) return vr;
   }

   /* 0: back opaque, 1: front opaque; mixed kinds add 2: back non-opaque, 3: front non-opaque. */
   VKC(build_blas(m, 0, 0, 1));
   VKC(build_blas(m, 1, 1, 1));
   m->blas_count = 2u;
   if (spec->mixed_opacity) {
      VKC(build_blas(m, 2, 0, 0));
      VKC(build_blas(m, 3, 1, 0));
      m->blas_count = 4u;
   }
   m->total_tris = m->blas_tris * RT_RF_INSTANCES;

   VkDeviceAddress addr[4] = {0};
   for (uint32_t i = 0; i < m->blas_count; i++) {
      VkAccelerationStructureDeviceAddressInfoKHR ai = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
         .accelerationStructure = m->blas[i]};
      addr[i] = c->GetASAddress(c->dev, &ai);
   }

   VKC(vk_buf_create(c, &m->inst_buf, (VkDeviceSize)RT_RF_INSTANCES * sizeof(VkAccelerationStructureInstanceKHR),
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                     1));
   VkAccelerationStructureInstanceKHR *in = m->inst_buf.map;
   memset(in, 0, (size_t)RT_RF_INSTANCES * sizeof(*in));
   const uint32_t map_opaque[4] = {0, 1, 0, 1};
   const uint32_t map_mixed[4] = {2, 3, 0, 1};
   const uint32_t *imap = spec->mixed_opacity ? map_mixed : map_opaque;
   for (uint32_t i = 0; i < RT_RF_INSTANCES; i++) {
      in[i].transform.matrix[0][0] = 1.0f;
      in[i].transform.matrix[1][1] = 1.0f;
      in[i].transform.matrix[2][2] = 1.0f;
      in[i].transform.matrix[2][3] = (float)i * RT_RF_DZ;
      in[i].instanceCustomIndex = i;
      in[i].mask = 0xffu;
      in[i].flags = 0;
      in[i].accelerationStructureReference = addr[imap[i]];
   }

   VkAccelerationStructureGeometryKHR ig = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = m->inst_buf.addr}};
   VkAccelerationStructureBuildGeometryInfoKHR ti = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .geometryCount = 1,
      .pGeometries = &ig};
   VKC(build_as_once(c, &ti, RT_RF_INSTANCES, &m->tlas_buf, &m->tlas, &m->tlas_bytes));

   rt_rayflags_init_pc(spec, p->layers, p->rays, &m->pc);

   VkDescriptorSetLayoutBinding b[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
   VkDescriptorSetLayoutCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = b};
   VKC(vkCreateDescriptorSetLayout(c->dev, &dci, NULL, &m->dsl));
   VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(m->pc)};
   VkPipelineLayoutCreateInfo pli = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &m->dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pr};
   VKC(vkCreatePipelineLayout(c->dev, &pli, NULL, &m->pl));

   const char *spv_name = spec->anyhit ? "rayflags_anyhit.comp" : "rayflags.comp";
   const vk_spv *x = vk_find_spv(spv_name);
   if (!x) return VK_ERROR_INITIALIZATION_FAILED;
   VkShaderModule mod;
   VKC(vk_shader(c, x->code, x->size, &mod));

   struct {
      uint32_t ray_flags;
      VkBool32 dynamic_flags;
   } sdata = {spec->dynamic_flags ? 0u : spec->ray_flags, spec->dynamic_flags ? VK_TRUE : VK_FALSE};
   VkSpecializationMapEntry smap[2] = {
      {0, 0, sizeof(uint32_t)},
      {1, sizeof(uint32_t), sizeof(VkBool32)}};
   VkSpecializationInfo sinfo = {.mapEntryCount = 2, .pMapEntries = smap, .dataSize = sizeof(sdata), .pData = &sdata};

   VkComputePipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = c->exec_props_enabled ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
         .pSpecializationInfo = spec->anyhit ? NULL : &sinfo},
      .layout = m->pl};
   vk_marker("rayflags");
   VkResult vr = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &ci, NULL, &m->pipe);
   vk_marker("internal");
   vkDestroyShaderModule(c->dev, mod, NULL);
   VKC(vr);

   VkDescriptorPoolSize ps[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, depth},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, depth}};
   VkDescriptorPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = depth,
      .poolSizeCount = 2,
      .pPoolSizes = ps};
   VKC(vkCreateDescriptorPool(c->dev, &pci, NULL, &m->dp));

   for (uint32_t i = 0; i < depth; i++) {
      VKC(vk_buf_create(c, &m->out[i], (VkDeviceSize)p->rays * 4u,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        0));
      VkDescriptorSetAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = m->dp,
         .descriptorSetCount = 1,
         .pSetLayouts = &m->dsl};
      VKC(vkAllocateDescriptorSets(c->dev, &ai, &m->set[i]));
      VkWriteDescriptorSetAccelerationStructureKHR wa = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &m->tlas};
      VkDescriptorBufferInfo bo = {m->out[i].buf, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet w[2] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .pNext = &wa,
          .dstSet = m->set[i],
          .dstBinding = 0,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = m->set[i],
          .dstBinding = 1,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &bo}};
      vkUpdateDescriptorSets(c->dev, 2, w, 0, NULL);
   }
   return VK_SUCCESS;
}

static VkResult verify_once(rf_ctx *m, rt_rayflags_check *chk)
{
   vk_ctx *c = m->c;
   VkDeviceSize bytes = (VkDeviceSize)m->pc.nrays * 4u;
   vk_buf rb = {0};
   VKC(vk_buf_create(c, &rb, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1));
   memset(rb.map, 0x7f, (size_t)bytes);

   VkCommandBuffer cb;
   VkResult vr = vk_oneshot_begin(c, &cb);
   if (vr == VK_SUCCESS) {
      /* Poison slot 0 with NaN before a fresh untimed dispatch so stale results cannot pass. */
      vkCmdFillBuffer(cb, m->out[0].buf, 0, bytes, 0x7fc00000u);
      vk_barrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl, 0, 1, &m->set[0], 0, NULL);
      vkCmdPushConstants(cb, m->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(m->pc), &m->pc);
      vkCmdDispatch(cb, (m->pc.nrays + 63u) / 64u, 1, 1);
      vk_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
      VkBufferCopy copy = {.size = bytes};
      vkCmdCopyBuffer(cb, m->out[0].buf, rb.buf, 1, &copy);
      vr = vk_oneshot_end(c, cb);
   }
   if (vr == VK_SUCCESS) rt_rayflags_verify(m->spec, m->p->layers, &m->pc, (const float *)rb.map, chk);
   vk_buf_destroy(c, &rb);
   return vr;
}

static void teardown(rf_ctx *m)
{
   vk_ctx *c = m->c;
   vkDeviceWaitIdle(c->dev);
   for (uint32_t i = 0; i < VK_STREAM_MAX; i++) vk_buf_destroy(c, &m->out[i]);
   if (m->tlas) c->DestroyAS(c->dev, m->tlas, NULL);
   vk_buf_destroy(c, &m->tlas_buf);
   for (uint32_t i = 0; i < 4; i++) {
      if (m->blas[i]) c->DestroyAS(c->dev, m->blas[i], NULL);
      vk_buf_destroy(c, &m->blas_buf[i]);
   }
   vk_buf_destroy(c, &m->vbuf[0]);
   vk_buf_destroy(c, &m->vbuf[1]);
   vk_buf_destroy(c, &m->inst_buf);
   if (m->pipe) vkDestroyPipeline(c->dev, m->pipe, NULL);
   if (m->pl) vkDestroyPipelineLayout(c->dev, m->pl, NULL);
   if (m->dsl) vkDestroyDescriptorSetLayout(c->dev, m->dsl, NULL);
   if (m->dp) vkDestroyDescriptorPool(c->dev, m->dp, NULL);
   if (m->qp) vkDestroyQueryPool(c->dev, m->qp, NULL);
   rt_vec_free(&m->gpu_us);
   rt_vec_free(&m->gap_us);
}

static int run_one(vk_ctx *c, const rt_params *p, const rt_run *r, const rt_rayflags_spec *spec, uint32_t depth)
{
   rf_ctx m;
   memset(&m, 0, sizeof(m));
   m.c = c;
   m.p = p;
   m.spec = spec;
   if (depth > VK_STREAM_MAX) depth = VK_STREAM_MAX;
   m.ts_ok = c->props.limits.timestampComputeAndGraphics && c->props.limits.timestampPeriod > 0;
   m.ts_ns = c->props.limits.timestampPeriod;
   uint64_t t0 = rt_now_ns();

   VkResult vr = setup_rf(&m, depth);
   if (vr == VK_SUCCESS) {
      VkQueryPoolCreateInfo qi = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_TIMESTAMP,
         .queryCount = depth * 2};
      vr = vkCreateQueryPool(c->dev, &qi, NULL, &m.qp);
      if (vr == VK_SUCCESS) vkResetQueryPool(c->dev, m.qp, 0, depth * 2);
   }
   if (vr != VK_SUCCESS) {
      char e[96];
      snprintf(e, sizeof(e), "setup failed (Vulkan error %d)", vr);
      rt_result_fail(RT_TEST_RAYFLAGS, p, r, depth, e);
      teardown(&m);
      return -1;
   }

   vk_stream st;
   vk_stream_ops ops = {&m, record_rf, complete};
   vr = vk_stream_init(&st, c, depth, ops);
   vk_stream_stats un = {0}, tm = {0};
   if (vr == VK_SUCCESS) vr = vk_stream_phase(&st, 0, r->warmup_ms, 0, 0, NULL);
   if (vr == VK_SUCCESS) vr = vk_stream_phase(&st, r->runs, r->run_ms, r->frames, 0, &un);
   if (vr == VK_SUCCESS && r->timestamps && m.ts_ok) vr = vk_stream_phase(&st, 3, r->run_ms, r->frames, 1, &tm);
   if (vr == VK_SUCCESS) vr = vk_stream_drain(&st);
   vk_stream_destroy(&st);

   rt_rayflags_check chk = {0};
   if (vr == VK_SUCCESS) vr = verify_once(&m, &chk);
   if (vr != VK_SUCCESS) {
      char e[96];
      snprintf(e, sizeof(e), "Vulkan error %d during the run", vr);
      rt_result_fail(RT_TEST_RAYFLAGS, p, r, depth, e);
      teardown(&m);
      vk_stream_stats_free(&un);
      vk_stream_stats_free(&tm);
      return -1;
   }

   int valid = chk.mismatches == 0 && chk.checked > chk.rays / 2u;
   rt_json j;
   rt_result_begin(&j, RT_TEST_RAYFLAGS, p, r->mode, depth);
   rt_json_str(&j, "status", valid ? "ok" : "fail");
   if (!valid) rt_json_str(&j, "error", "ray-query output did not match analytic layer reference");
   rt_result_windows(&j, r);
   rt_json_str(&j, "primary", "mrays_s");
   rt_json_obj(&j, "metrics");
   rt_vec ups = {0}, ups_t = {0}, rate = {0};
   double work = (double)p->rays;
   for (size_t i = 0; i < un.rate.n; i++) {
      rt_vec_push(&ups, 1e6 / un.rate.v[i]);
      rt_vec_push(&rate, un.rate.v[i] * work / 1e6);
   }
   for (size_t i = 0; i < tm.rate.n; i++) rt_vec_push(&ups_t, 1e6 / tm.rate.v[i]);
   rt_metric(&j, "us_per_submit", "us", "lower", ups.v, ups.n, 1);
   rt_metric(&j, "mrays_s", "Mray/s", "higher", rate.v, rate.n, 1);
   rt_metric(&j, "latency_us", "us", "lower", un.latency_us.v, un.latency_us.n, 0);
   rt_metric(&j, "record_cpu_us", "us", "lower", un.record_us.v, un.record_us.n, 0);
   rt_metric(&j, "submit_cpu_us", "us", "lower", un.submit_us.v, un.submit_us.n, 0);
   rt_metric(&j, "gpu_us", "us", "lower", m.gpu_us.v, m.gpu_us.n, 0);
   rt_metric(&j, "gpu_gap_us", "us", "lower", m.gap_us.v, m.gap_us.n, 0);
   rt_metric(&j, "us_per_submit_timed", "us", "lower", ups_t.v, ups_t.n, 1);
   if (m.gpu_us.n) {
      rt_vec gr = {0};
      for (size_t i = 0; i < m.gpu_us.n; i++)
         if (m.gpu_us.v[i] > 0) rt_vec_push(&gr, work / m.gpu_us.v[i]);
      rt_metric(&j, "mrays_s_gpu", "Mray/s", "higher", gr.v, gr.n, 0);
      rt_vec_free(&gr);
   }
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
   char crc_hex[9];
   snprintf(crc_hex, sizeof(crc_hex), "%08x", chk.crc);
   rt_json_str(&j, "crc", crc_hex);
   rt_json_bool(&j, "valid", valid);
   rt_json_end(&j);

   rt_json_obj(&j, "info");
   rt_json_str(&j, "api", "vulkan");
   rt_json_str(&j, "device", c->props.deviceName);
   rt_json_str(&j, "driver", c->driver.driverInfo);
   rt_json_int(&j, "layers", p->layers);
   rt_json_int(&j, "instances", RT_RF_INSTANCES);
   rt_json_int(&j, "triangles", m.total_tris);
   rt_json_int(&j, "blas_count", m.blas_count);
   rt_json_int(&j, "blas_bytes", (int64_t)m.blas_bytes);
   rt_json_int(&j, "tlas_bytes", (int64_t)m.tlas_bytes);
   char flags_hex[16];
   snprintf(flags_hex, sizeof(flags_hex), "0x%x", spec->ray_flags);
   rt_json_str(&j, "ray_flags", flags_hex);
   rt_json_bool(&j, "compact_scs_eligible", spec->compact_scs_eligible);
   if (r->shader_stats && m.pipe) {
      rt_json_obj(&j, "shader_stats");
      vk_pipeline_stats_json(c, m.pipe, &j, "rayflags");
      rt_json_end(&j);
   }
   rt_json_end(&j);

   rt_json_num(&j, "elapsed_s", (rt_now_ns() - t0) / 1e9);
   rt_result_print(&j);
   teardown(&m);
   vk_stream_stats_free(&un);
   vk_stream_stats_free(&tm);
   return 0;
}

int rt_vk_rayflags(vk_ctx *c, const rt_params *p, const rt_run *r)
{
   if (strcmp(r->mode, "queue")) {
      for (uint32_t d = 0; d < r->ndepths; d++)
         rt_result_skip(RT_TEST_RAYFLAGS, p, r, r->depths[d], "rt.rayflags runs only in mode=queue");
      return 0;
   }
   if (!c->has_as || !c->has_rq) {
      for (uint32_t d = 0; d < r->ndepths; d++)
         rt_result_skip(RT_TEST_RAYFLAGS, p, r, r->depths[d],
                        "device lacks VK_KHR_acceleration_structure/ray_query");
      return 0;
   }
   const rt_rayflags_spec *spec = rt_rayflags_find(p->kind);
   if (!spec) {
      rt_result_fail_depths(RT_TEST_RAYFLAGS, p, r,
                            "kind must be opaque_first_cull_back, opaque_cull_back, opaque_cull_front, "
                            "opaque_first, cull_no_opaque_cull_back, dynamic_flags, opaque_none or anyhit_fallback");
      return 0;
   }
   if (rt_rayflags_validate(p->layers, p->rays)) {
      rt_result_fail_depths(RT_TEST_RAYFLAGS, p, r, "layers must be a multiple of 4 in 4..128 and rays >= 1");
      return 0;
   }
   for (uint32_t d = 0; d < r->ndepths; d++)
      if (run_one(c, p, r, spec, r->depths[d])) break;
   return 0;
}
