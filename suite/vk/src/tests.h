// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "gb_common.h"

struct gb_test {
   const char *name;
   int (*run)(const struct gb_opts *o);
};
extern const struct gb_test gb_tests[];
/* Builds every suite pipeline and prints VK_KHR_pipeline_executable_properties
 * statistics as JSON lines (used for suite/FAIRNESS.md). */
int gb_shader_stats(const struct gb_opts *o);

/* Wave-1 90%-coverage Vulkan benchmarks (tests_wave1.c). */
int gb_run_compute_uber(const struct gb_opts *o);
int gb_run_compute_conv2d(const struct gb_opts *o);
int gb_run_compute_stereo(const struct gb_opts *o);
int gb_run_compute_edge(const struct gb_opts *o);
int gb_run_render_deferred(const struct gb_opts *o);
int gb_run_concurrent_sram(const struct gb_opts *o);
int gb_run_render_mdi(const struct gb_opts *o);
int gb_run_compile_pso(const struct gb_opts *o);
int gb_run_compress_bw(const struct gb_opts *o);
int gb_run_overlap_passes(const struct gb_opts *o);

/* Wave-2 90%-coverage heavy-game / AAA Vulkan benchmarks (tests_wave2.c). */
int gb_run_render_shadow(const struct gb_opts *o);
int gb_run_compute_cull_mdi(const struct gb_opts *o);
int gb_run_render_bindless_ubo(const struct gb_opts *o);
int gb_run_compute_fp16(const struct gb_opts *o);
int gb_run_transfer_ops(const struct gb_opts *o);
int gb_run_render_postfx(const struct gb_opts *o);

/* Wave-3 AGX3 / M4-M5 compute & MSAA Vulkan benchmarks (tests_wave3.c). */
int gb_run_compute_blur_fp32(const struct gb_opts *o);
int gb_run_compute_corner_ring(const struct gb_opts *o);
int gb_run_compute_desc_search(const struct gb_opts *o);
int gb_run_compute_chain(const struct gb_opts *o);
int gb_run_render_msaa_merge(const struct gb_opts *o);
int gb_run_render_pass_chain(const struct gb_opts *o);
int gb_run_compute_deferred_light(const struct gb_opts *o);

/* AAA native-resolution Vulkan benchmarks (tests_aaa.c). */
int gb_run_render_pass_split(const struct gb_opts *o);

/* Queue rebind & context-churn Vulkan benchmarks (tests_rebind.c). */
int gb_run_queue_rebind(const struct gb_opts *o);
int gb_run_queue_churn(const struct gb_opts *o);

/* GTA V / D3D12-on-Vulkan driver bottleneck benchmarks (tests_gtav.c). */
int gb_run_render_storage_meta_discard(const struct gb_opts *o);
int gb_run_render_aliased_heap_pipeline(const struct gb_opts *o);
int gb_run_render_gbuf_pre_gfx(const struct gb_opts *o);
int gb_run_compute_tile_reduce(const struct gb_opts *o);
int gb_run_compute_small_dispatches(const struct gb_opts *o);
/* AAA native-resolution draw/timestamp/tiny-pass benchmarks (tests_aaa_native.c). */
int gb_run_render_ts_query_passes(const struct gb_opts *o);
int gb_run_render_dx11_draws(const struct gb_opts *o);
int gb_run_render_material(const struct gb_opts *o);
int gb_run_render_tiny_passes(const struct gb_opts *o);
/* Cyberpunk 2077 representative GPU benchmarks (tests_cp2077.c). */
int gb_run_compute_volumetric_fog(const struct gb_opts *o);
int gb_run_compute_tiled_lighting(const struct gb_opts *o);
int gb_run_render_gbuf_opaque(const struct gb_opts *o);
int gb_run_render_depth_clear_load(const struct gb_opts *o);
int gb_run_render_disjoint_att_barriers(const struct gb_opts *o);
int gb_run_desc_pool_churn(const struct gb_opts *o);
