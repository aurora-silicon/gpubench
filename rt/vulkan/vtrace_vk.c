// SPDX-License-Identifier: GPL-2.0-only
/* trace=pipeline: the reflection pass as a ray-tracing pipeline (raygen + closest hit + any hit +
 * two miss shaders), with the same per-pixel shading as the ray-query compute shader. */
#include "rtvk.h"
#include <string.h>

static VkPipelineLayout g_layout;

const char *const rt_vtrace_reflect[5] = {"rtpipe.rgen", "rtpipe.rmiss", "rtpipe_shadow.rmiss", "rtpipe.rchit",
                                          "rtpipe.rahit"};
const char *const rt_vtrace_frame[5] = {"frame.rgen", "frame.rmiss", "frame.rmiss", "frame.rchit",
                                           "frame.rahit"};
const char *const rt_vtrace_materials[5] = {"frame_mat.rgen", "frame_mat.rmiss", "frame_mat.rmiss", "frame_mat.rchit",
                                            "frame.rahit"};

VkResult rt_vtrace_create(rt_vtrace *v, vk_ctx *c, VkPipelineLayout layout, const char *const names[5], int check,
                          const rt_vtrace_records *records)
{
   static const rt_vtrace_records one = {1, 1, 0, NULL};
   const rt_vtrace_records *rec = records ? records : &one;
   if (!rec->nhit || rec->nhit > RT_VTRACE_MAX_HIT) return VK_ERROR_INITIALIZATION_FAILED;
   memset(v, 0, sizeof(*v));
   g_layout = layout;
   static const VkShaderStageFlagBits stages[5] = {VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
                                                   VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
                                                   VK_SHADER_STAGE_ANY_HIT_BIT_KHR};
   VkShaderModule mods[5];
   VkPipelineShaderStageCreateInfo st[4 + RT_VTRACE_MAX_HIT];  /* closest hit 1.. after the five */
   /* check: the census frame's variant (rtshade.glsl CHECK, specialization constant 0 of the raygen shader) */
   VkBool32 chk = check ? VK_TRUE : VK_FALSE;
   VkSpecializationMapEntry me = {0, 0, sizeof(VkBool32)};
   VkSpecializationInfo si = {1, &me, sizeof(chk), &chk};
   for (int i = 0; i < 5; i++) {
      const vk_spv *x = vk_find_spv(names[i]);
      VKC(vk_shader(c, x->code, x->size, &mods[i]));
      st[i] = (VkPipelineShaderStageCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = stages[i],
                                                .module = mods[i],
                                                .pName = "main",
                                                .pSpecializationInfo = i == 0 ? &si : NULL};
   }
   uint32_t index[RT_VTRACE_MAX_HIT];
   VkSpecializationInfo hit_si[RT_VTRACE_MAX_HIT];
   VkSpecializationMapEntry hit_me = {0, 0, sizeof(uint32_t)};
   for (uint32_t i = 0; records && i < rec->nhit; i++) {
      index[i] = i;
      hit_si[i] = (VkSpecializationInfo){1, &hit_me, sizeof(uint32_t), &index[i]};
      if (i) st[4 + i] = st[3];
      st[i ? 4 + i : 3].pSpecializationInfo = &hit_si[i];
   }
   const uint32_t ngroups = 3 + rec->nhit;
   VkRayTracingShaderGroupCreateInfoKHR g[3 + RT_VTRACE_MAX_HIT];
   for (uint32_t i = 0; i < ngroups; i++)
      g[i] = (VkRayTracingShaderGroupCreateInfoKHR){.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
                                                    .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
                                                    .generalShader = VK_SHADER_UNUSED_KHR,
                                                    .closestHitShader = VK_SHADER_UNUSED_KHR,
                                                    .anyHitShader = VK_SHADER_UNUSED_KHR,
                                                    .intersectionShader = VK_SHADER_UNUSED_KHR};
   g[0].generalShader = 0;
   g[1].generalShader = 1;
   g[2].generalShader = 2;
   for (uint32_t i = 0; i < rec->nhit; i++) {
      g[3 + i].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
      g[3 + i].closestHitShader = i ? 4 + i : 3;
      g[3 + i].anyHitShader = 4;
   }
   VkRayTracingPipelineCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
                                           .flags = c->exec_props_enabled ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0,
                                           .stageCount = 4 + rec->nhit,
                                           .pStages = st,
                                           .groupCount = ngroups,
                                           .pGroups = g,
                                           .maxPipelineRayRecursionDepth = 1,
                                           .layout = layout};
   vk_marker(check ? "rt_pipeline_check" : "rt_pipeline");
   VkResult r = c->CreateRTPipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &ci, NULL, &v->pipe);
   for (int i = 0; i < 5; i++) vkDestroyShaderModule(c->dev, mods[i], NULL);
   vk_marker("internal");
   if (r != VK_SUCCESS) return r;

   uint32_t hs = c->rtprops.shaderGroupHandleSize, ha = c->rtprops.shaderGroupHandleAlignment,
            ba = c->rtprops.shaderGroupBaseAlignment;
   uint32_t stride = (hs + ha - 1) / ha * ha;
   uint32_t region = (stride + ba - 1) / ba * ba;
   uint32_t hit_stride = (hs + rec->bytes + ha - 1) / ha * ha;
   uint8_t handles[(3 + RT_VTRACE_MAX_HIT) * 64];
   if (hs > 64 || hit_stride > c->rtprops.maxShaderGroupStride) return VK_ERROR_INITIALIZATION_FAILED;
   VKC(c->GetRTGroupHandles(c->dev, v->pipe, 0, ngroups, ngroups * hs, handles));
   /* regions: raygen | miss (2) | hit (a record per instance, or one) */
   VkDeviceSize miss_sz = (2 * stride + ba - 1) / ba * ba;
   VKC(vk_buf_create(c, &v->sbt, region + miss_sz + (VkDeviceSize)hit_stride * rec->count,
                     VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 1));
   uint8_t *m = v->sbt.map;
   memcpy(m, handles, hs);
   memcpy(m + region, handles + hs, hs);
   memcpy(m + region + stride, handles + 2 * hs, hs);
   for (uint32_t i = 0; i < rec->count; i++) {
      uint8_t *dst = m + region + miss_sz + (size_t)hit_stride * i;
      memcpy(dst, handles + (3 + i % rec->nhit) * hs, hs);
      if (rec->bytes) memcpy(dst + hs, (const uint8_t *)rec->recs + (size_t)rec->bytes * i, rec->bytes);
   }
   v->rgen = (VkStridedDeviceAddressRegionKHR){v->sbt.addr, region, region};
   v->miss = (VkStridedDeviceAddressRegionKHR){v->sbt.addr + region, stride, 2 * stride};
   v->hit = (VkStridedDeviceAddressRegionKHR){v->sbt.addr + region + miss_sz, hit_stride,
                                              (VkDeviceSize)hit_stride * rec->count};
   v->call = (VkStridedDeviceAddressRegionKHR){0, 0, 0};
   return VK_SUCCESS;
}

void rt_vtrace_record(rt_vtrace *v, VkCommandBuffer cb, VkDescriptorSet set, uint32_t w, uint32_t h)
{
   extern PFN_vkCmdTraceRaysKHR rt_vk_trace_rays;
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, v->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, g_layout, 0, 1, &set, 0, NULL);
   rt_vk_trace_rays(cb, &v->rgen, &v->miss, &v->hit, &v->call, w, h, 1);
}

void rt_vtrace_destroy(rt_vtrace *v, vk_ctx *c)
{
   if (v->pipe) vkDestroyPipeline(c->dev, v->pipe, NULL);
   vk_buf_destroy(c, &v->sbt);
   memset(v, 0, sizeof(*v));
}
