// SPDX-License-Identifier: GPL-2.0-only
/* CPU references for the game-derived benchmarks, shared by the Vulkan and Metal executors. */
#pragma once
#include <stdint.h>

/* compute.tile_reduce: R32_UINT input of w x h texels (positive float bit patterns, as a depth
 * buffer read as integers). */
void gb_tile_reduce_fill_input(uint32_t *in, uint32_t w, uint32_t h);
/* Per tile x tile tile, row-major over ceil(w / tile) x ceil(h / tile) tiles: (min, max, sum mod
 * 2^32, 0) of its texels, texels outside the image contributing (UINT32_MAX, 0, 0). Writes four
 * words per tile to `out` and returns their CRC-32. */
uint32_t gb_tile_reduce_ref(const uint32_t *in, uint32_t w, uint32_t h, uint32_t tile, uint32_t *out);

/* compute.small_dispatches: the 64 vec4 uniforms of small_dispatch.glsl (small integers, so every
 * product and sum is exact in fp32). */
void gb_small_dispatch_fill_uniforms(float *v);
/* The words of `count` dispatches of `groups` 32-thread workgroups each with `pre` uniform
 * statements and seed `seed`: thread t of dispatch d writes t * 3 + seed + acc at d * groups * 32 + t.
 * Writes count * groups * 32 words to `out` and returns their CRC-32. */
uint32_t gb_small_dispatch_ref(const float *v, uint32_t pre, uint32_t count, uint32_t groups, uint32_t seed,
                               uint32_t *out);

/* ---- Cyberpunk 2077 representative workload references ---- */

struct gb_check;

struct gb_cp_fog_light {
   float pos_rad[4];
   float col_int[4];
   float sh_scale[2];
   float sh_off_x;
   float sh_off_y;
   uint32_t flags;
   uint32_t mask;
   float falloff;
   float bias;
};

#define GB_CP_FOG_MAX_LIGHTS 32u

void gb_cp_fog_fill_inputs(float *ubo_64x4, struct gb_cp_fog_light *lights_32,
                           uint8_t *noise_32x32x16_rgba8, float *shadow_128x128_r32f,
                           uint16_t *lut_64x64_rgba16f);
/* Verifies every texel of the 3D RGBA16F volume is written within [0, 4] (rejecting
 * poison/NaN/Inf/clamped-max) and matches the CPU reference on a strided 3D grid
 * (step 8x4x4 for grid=full, 4x2x2 for grid=half) within fp16 tolerance. */
void gb_cp_fog_check(struct gb_check *chk, const uint16_t *got_rgba16f,
                     uint32_t wx, uint32_t wy, uint32_t wz, uint32_t nlights,
                     const float *ubo_64x4, const struct gb_cp_fog_light *lights_32,
                     const uint8_t *noise_32x32x16_rgba8, const float *shadow_128x128_r32f,
                     const uint16_t *lut_64x64_rgba16f);

#define GB_CP_LIGHT_COUNT 16u

void gb_cp_light_fill_inputs(float *depth_256x256_r32f, uint8_t *norm_256x256_rgba8,
                             uint8_t *albedo_256x256_rgba8, float *lights_16x2x4,
                             uint32_t *tile_masks, uint32_t tx, uint32_t ty, uint32_t seed);
void gb_cp_light_check(struct gb_check *chk, const uint16_t *got_rgba16f,
                       uint32_t w, uint32_t h, uint32_t steps, uint32_t seed,
                       const float *depth_256x256_r32f, const uint8_t *norm_256x256_rgba8,
                       const uint8_t *albedo_256x256_rgba8, const float *lights_16x2x4,
                       const uint32_t *tile_masks);

void gb_cp_gbuf_fill_inputs(uint8_t *norm_64x64_rgba8, uint8_t *rough_64x64_rgba8,
                            uint8_t *albedo_64x64_rgba8);
void gb_cp_gbuf_check(struct gb_check *chk, const uint8_t *got_rt2_rgba8,
                      const uint16_t *got_rt3_rg16f, uint32_t w, uint32_t h,
                      uint32_t draws, uint32_t seed,
                      const uint8_t *norm_64x64_rgba8, const uint8_t *rough_64x64_rgba8,
                      const uint8_t *albedo_64x64_rgba8);

void gb_cp_depth_check_d32f(struct gb_check *chk, const float *got, uint32_t w, uint32_t h,
                            float quad_z, float clear_z);
void gb_cp_depth_check_d16(struct gb_check *chk, const uint16_t *got, uint32_t w, uint32_t h,
                           float quad_z, float clear_z);

void gb_cp_disjoint_color(uint32_t pass_idx, uint32_t seed, int cdm_feed, float rgba[4]);
void gb_cp_disjoint_uab_texel(uint32_t slot, uint8_t rgba[4]);
void gb_cp_disjoint_check_rgba8(struct gb_check *chk, const uint8_t *got, uint32_t w, uint32_t h,
                                const float expect_rgba[4], int tol);
