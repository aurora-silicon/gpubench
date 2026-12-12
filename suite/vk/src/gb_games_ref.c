// SPDX-License-Identifier: GPL-2.0-only
#include "gb_games_ref.h"
#include "gb_common.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void
gb_tile_reduce_fill_input(uint32_t *in, uint32_t w, uint32_t h)
{
   for (uint32_t y = 0; y < h; y++)
      for (uint32_t x = 0; x < w; x++) {
         uint32_t v = x * 0x9e3779b1u ^ y * 0x85ebca77u;
         v ^= v >> 15;
         v *= 0x2c1b3c6du;
         v ^= v >> 12;
         /* 0x3c000000 .. 0x3f7fffff: floats from 2^-7 to just below 1 */
         in[(size_t)y * w + x] = 0x3c000000u + v % 0x03800000u;
      }
}

uint32_t
gb_tile_reduce_ref(const uint32_t *in, uint32_t w, uint32_t h, uint32_t tile, uint32_t *out)
{
   uint32_t tx = (w + tile - 1) / tile, ty = (h + tile - 1) / tile;
   for (uint32_t j = 0; j < ty; j++)
      for (uint32_t i = 0; i < tx; i++) {
         uint32_t mn = UINT32_MAX, mx = 0, sum = 0;
         for (uint32_t y = j * tile; y < (j + 1) * tile && y < h; y++)
            for (uint32_t x = i * tile; x < (i + 1) * tile && x < w; x++) {
               uint32_t v = in[(size_t)y * w + x];
               mn = v < mn ? v : mn;
               mx = v > mx ? v : mx;
               sum += v;
            }
         uint32_t *o = out + ((size_t)j * tx + i) * 4;
         o[0] = mn;
         o[1] = mx;
         o[2] = sum;
         o[3] = 0;
      }
   return gb_crc32(out, (size_t)tx * ty * 16);
}

void
gb_small_dispatch_fill_uniforms(float *v)
{
   for (uint32_t i = 0; i < 64; i++) {
      v[i * 4 + 0] = (float)(i % 3);
      v[i * 4 + 1] = (float)(i % 2);
      v[i * 4 + 2] = (float)(i % 5 == 0);
      v[i * 4 + 3] = 0.0f;
   }
}

uint32_t
gb_small_dispatch_ref(const float *v, uint32_t pre, uint32_t count, uint32_t groups, uint32_t seed,
                      uint32_t *out)
{
   float acc = 0.0f;
   for (uint32_t i = 0; i < pre; i++)
      acc = v[(i & 63) * 4 + 0] * v[((i * 5 + 3) & 63) * 4 + 1] + (acc + v[((i * 11 + 7) & 63) * 4 + 2]);
   const uint32_t per = groups * 32;
   for (uint32_t d = 0; d < count; d++)
      for (uint32_t t = 0; t < per; t++)
         out[(size_t)d * per + t] = t * 3u + seed + (uint32_t)acc;
   return gb_crc32(out, (size_t)count * per * 4);
}

/* ---- Cyberpunk 2077 representative workload references ---- */

static float
cp_clampf(float v, float lo, float hi)
{
   return v < lo ? lo : v > hi ? hi : v;
}

static uint16_t
cp_f32_to_f16(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   uint32_t sign = (u >> 16) & 0x8000u;
   int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
   uint32_t mant = u & 0x7fffffu;
   if (exp <= 0) {
      if (exp < -10)
         return (uint16_t)sign;
      mant |= 0x800000u;
      uint32_t shift = (uint32_t)(14 - exp);
      uint32_t half_m = (mant + (1u << (shift - 1u))) >> shift;
      return (uint16_t)(sign | half_m);
   }
   if (exp >= 31)
      return (uint16_t)(sign | 0x7c00u);
   uint32_t half_m = (mant + 0x1000u) >> 13;
   if (half_m == 0x400u) {
      half_m = 0;
      exp++;
      if (exp >= 31)
         return (uint16_t)(sign | 0x7c00u);
   }
   return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
}

static float
cp_f16_to_f32(uint16_t h)
{
   uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
   uint32_t exp = (h >> 10) & 0x1fu;
   uint32_t mant = h & 0x3ffu;
   uint32_t u;
   if (exp == 0) {
      if (mant == 0) {
         u = sign;
      } else {
         int e = -14;
         while ((mant & 0x400u) == 0) {
            mant <<= 1;
            e--;
         }
         mant &= 0x3ffu;
         u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
      }
   } else if (exp == 31) {
      u = sign | 0x7f800000u | (mant << 13);
   } else {
      u = sign | ((exp + 112u) << 23) | (mant << 13);
   }
   float f;
   memcpy(&f, &u, sizeof(f));
   return f;
}

static bool
cp_fp16_near(uint16_t got, uint16_t want, int max_ulps)
{
   /* Reject NaN/Inf/poison (0xffff). */
   if ((got & 0x7c00u) == 0x7c00u)
      return false;
   if (got == want)
      return true;
   int32_t gi = (got & 0x8000u) ? -(int32_t)(got & 0x7fffu) : (int32_t)(got & 0x7fffu);
   int32_t wi = (want & 0x8000u) ? -(int32_t)(want & 0x7fffu) : (int32_t)(want & 0x7fffu);
   if (abs(gi - wi) <= max_ulps)
      return true;
   float gf = cp_f16_to_f32(got);
   float wf = cp_f16_to_f32(want);
   return fabsf(gf - wf) <= 0.004f;
}

static uint8_t
cp_unorm8(float v)
{
   v = cp_clampf(v, 0.0f, 1.0f);
   return (uint8_t)(v * 255.0f + 0.5f);
}

static uint32_t
cp_hash(uint32_t x)
{
   x ^= x >> 16;
   x *= 0x7feb352du;
   x ^= x >> 15;
   x *= 0x846ca68bu;
   x ^= x >> 16;
   return x;
}

/* ---- 1. compute.volumetric_fog ---- */

void
gb_cp_fog_fill_inputs(float *ubo_64x4, struct gb_cp_fog_light *lights_32,
                      uint8_t *noise_32x32x16_rgba8, float *shadow_128x128_r32f,
                      uint16_t *lut_64x64_rgba16f)
{
   for (uint32_t i = 0; i < 64u; i++) {
      ubo_64x4[i * 4 + 0] = 0.25f + (float)(i & 7u) * 0.0625f;
      ubo_64x4[i * 4 + 1] = 0.125f + (float)((i * 3u) & 7u) * 0.0625f;
      ubo_64x4[i * 4 + 2] = 0.5f - (float)((i * 5u) & 7u) * 0.03125f;
      ubo_64x4[i * 4 + 3] = 0.25f + (float)(i & 3u) * 0.125f;
   }
   for (uint32_t i = 0; i < GB_CP_FOG_MAX_LIGHTS; i++) {
      struct gb_cp_fog_light *L = &lights_32[i];
      L->pos_rad[0] = ((float)((i * 7u + 3u) & 15u) + 0.5f) * (1.0f / 16.0f);
      L->pos_rad[1] = ((float)((i * 11u + 5u) & 15u) + 0.5f) * (1.0f / 16.0f);
      L->pos_rad[2] = ((float)((i * 5u + 1u) & 15u) + 0.5f) * (1.0f / 16.0f);
      L->pos_rad[3] = 1.5f + (float)(i & 3u) * 0.5f;
      L->col_int[0] = 0.25f + (float)(i & 7u) * 0.09375f;
      L->col_int[1] = 0.20f + (float)((i * 3u) & 7u) * 0.09375f;
      L->col_int[2] = 0.30f + (float)((i * 5u) & 7u) * 0.0625f;
      L->col_int[3] = 0.1875f + (float)(i & 3u) * 0.0625f;
      L->sh_scale[0] = 0.5f + (float)(i & 3u) * 0.125f;
      L->sh_scale[1] = 0.375f + (float)((i >> 2) & 3u) * 0.125f;
      L->sh_off_x = 0.4f + (float)(i & 7u) * 0.0625f;
      L->sh_off_y = 0.3f + (float)((i * 3u) & 7u) * 0.0625f;
      L->flags = ((i & 3u) << 24) | 0x00010203u;
      L->mask = (((i * 5u + 1u) & 31u) << 16) | 0x0000cafeu;
      L->falloff = 0.0625f + (float)(i & 3u) * 0.03125f;
      L->bias = 0.25f + (float)(i & 7u) * 0.0625f;
   }
   for (uint32_t z = 0; z < 16u; z++)
      for (uint32_t y = 0; y < 32u; y++)
         for (uint32_t x = 0; x < 32u; x++) {
            uint32_t h = cp_hash(x + y * 37u + z * 1021u);
            size_t idx = ((size_t)z * 32u * 32u + (size_t)y * 32u + x) * 4u;
            noise_32x32x16_rgba8[idx + 0] = (uint8_t)(64u + (h & 127u));
            noise_32x32x16_rgba8[idx + 1] = (uint8_t)(48u + ((h >> 8) & 127u));
            noise_32x32x16_rgba8[idx + 2] = (uint8_t)(32u + ((h >> 16) & 127u));
            noise_32x32x16_rgba8[idx + 3] = 255u;
         }
   for (uint32_t y = 0; y < 128u; y++)
      for (uint32_t x = 0; x < 128u; x++) {
         uint32_t h = cp_hash(x * 13u + y * 257u + 17u);
         shadow_128x128_r32f[(size_t)y * 128u + x] = (float)(h & 255u) * (1.0f / 256.0f);
      }
   for (uint32_t y = 0; y < 64u; y++)
      for (uint32_t x = 0; x < 64u; x++) {
         uint32_t h = cp_hash(x * 19u + y * 131u + 99u);
         size_t idx = ((size_t)y * 64u + x) * 4u;
         lut_64x64_rgba16f[idx + 0] = cp_f32_to_f16(0.5f + (float)(h & 63u) * (1.0f / 128.0f));
         lut_64x64_rgba16f[idx + 1] = cp_f32_to_f16(0.5f + (float)((h >> 6) & 63u) * (1.0f / 128.0f));
         lut_64x64_rgba16f[idx + 2] = cp_f32_to_f16(0.5f + (float)((h >> 12) & 63u) * (1.0f / 128.0f));
         lut_64x64_rgba16f[idx + 3] = cp_f32_to_f16(1.0f);
      }
}

void
gb_cp_fog_check(struct gb_check *chk, const uint16_t *got_rgba16f,
                uint32_t wx, uint32_t wy, uint32_t wz, uint32_t nlights,
                const float *ubo_64x4, const struct gb_cp_fog_light *lights_32,
                const uint8_t *noise_32x32x16_rgba8, const float *shadow_128x128_r32f,
                const uint16_t *lut_64x64_rgba16f)
{
   size_t total_vox = (size_t)wx * wy * wz;
   chk->done = true;
   chk->crc = gb_crc32(got_rgba16f, total_vox * 8u);
   chk->valid = true;

   /* First verify every froxel was written: valid outputs are clamped to [0, 4],
    * so reject NaN/Inf/poison (0xffff, 0x7c00), clamped finite poison (0x7bff),
    * negative non-zero values, or anything > 4.0 (0x4400). */
   for (size_t i = 0; i < total_vox * 4u; i++) {
      uint16_t v = got_rgba16f[i];
      uint16_t mag = v & 0x7fffu;
      if (mag > 0x4400u || ((v & 0x8000u) && mag != 0u)) {
         gb_log("volumetric_fog poison/out-of-range at half %zu: 0x%04x", i, v);
         chk->valid = false;
         chk->expected = 0;
         return;
      }
   }

   float pre[4] = {0.0f, 0.0f, 0.0f, 0.0f};
   for (uint32_t p = 0; p < 16u; p++)
      for (int c = 0; c < 4; c++)
         pre[c] = fmaf(ubo_64x4[p * 4 + c], ubo_64x4[(p + 16u) * 4 + c],
                       pre[c] + ubo_64x4[(p + 32u) * 4 + c] * 0.0625f);
   float pre_gain = cp_clampf(0.75f + (pre[0] + pre[1] + pre[2] + pre[3]) * 0.0625f, 0.5f, 1.5f);

   uint32_t sx_step = wx >= 320u ? 8u : 4u;
   uint32_t sy_step = wy >= 200u ? 4u : 2u;
   uint32_t sz_step = wz >= 96u ? 4u : 2u;
   uint32_t exp_crc = 0u;
   for (uint32_t z = 0; z < wz; z += sz_step) {
      float slice_scale = ubo_64x4[(48u + (z & 15u)) * 4u];
      float fz = ((float)z + 0.5f) / (float)wz;
      for (uint32_t y = 0; y < wy; y += sy_step) {
         float fy = ((float)y + 0.5f) / (float)wy;
         for (uint32_t x = 0; x < wx; x += sx_step) {
            float fx = ((float)x + 0.5f) / (float)wx;
            size_t bni = ((size_t)(z & 15u) * 32u * 32u + (size_t)(y & 31u) * 32u + (x & 31u)) * 4u;
            float bd0 = (float)noise_32x32x16_rgba8[bni + 0] * (1.0f / 255.0f);
            float bd1 = (float)noise_32x32x16_rgba8[bni + 1] * (1.0f / 255.0f);
            size_t li = ((size_t)((y + z) & 63u) * 64u + ((x + z) & 63u)) * 4u;
            float lut0 = cp_f16_to_f32(lut_64x64_rgba16f[li + 0]);
            float lut1 = cp_f16_to_f32(lut_64x64_rgba16f[li + 1]);
            float lut2 = cp_f16_to_f32(lut_64x64_rgba16f[li + 2]);

            float sc0 = 0.03125f * bd0, sc1 = 0.03125f * bd0, sc2 = 0.03125f * bd0;
            float ext = 0.0625f * bd1 * slice_scale;
            for (uint32_t i = 0; i < nlights; i++) {
               const struct gb_cp_fog_light *L = &lights_32[i];
               uint32_t ltype = (L->flags & 0xff000000u) >> 24;
               uint32_t layer = (L->mask & 0x00ff0000u) >> 16;
               float dx = fx - L->pos_rad[0], dy = fy - L->pos_rad[1], dz = fz - L->pos_rad[2];
               float dist2 = dx * dx + dy * dy + dz * dz;
               float atten = 1.0f - dist2 * L->pos_rad[3];
               if (atten < 0.0f) atten = 0.0f;

               uint32_t sx0 = (x + layer * 3u + i * 7u) & 127u;
               uint32_t sy0 = (y + ltype * 5u + z) & 127u;
               uint32_t sx1 = (sx0 + 13u) & 127u;
               uint32_t sy1 = (sy0 + 29u) & 127u;
               float s0 = shadow_128x128_r32f[(size_t)sy0 * 128u + sx0];
               float s1 = shadow_128x128_r32f[(size_t)sy1 * 128u + sx1];

               uint32_t nx = (x + i * 5u) & 31u;
               uint32_t ny = (y + i * 3u) & 31u;
               uint32_t nz = (z + i) & 15u;
               size_t ni = ((size_t)nz * 32u * 32u + (size_t)ny * 32u + nx) * 4u;
               float n2x = (float)noise_32x32x16_rgba8[ni + 0] * (1.0f / 255.0f);
               float n2y = (float)noise_32x32x16_rgba8[ni + 1] * (1.0f / 255.0f);

               float vis0 = (s0 > L->bias) ? 1.0f : 0.25f;
               float vis1 = (s1 > L->bias) ? 1.0f : 0.25f;
               float sh = fmaf(fabsf(dx - dy), 0.25f, 0.5f) * (vis0 + vis1) * 0.5f;
               float spot = ltype ? cp_clampf(L->sh_scale[0] * L->sh_off_x + L->sh_scale[1] * L->sh_off_y, 0.25f, 1.0f)
                                  : 1.0f;
               float g = L->col_int[3] * atten * sh * spot * (0.5f + 0.5f * n2x);
               sc0 += L->col_int[0] * g;
               sc1 += L->col_int[1] * g;
               sc2 += L->col_int[2] * g;
               ext += L->falloff * atten * (0.25f + 0.5f * n2y);
            }
            uint16_t want[4] = {
               cp_f32_to_f16(cp_clampf(sc0 * lut0 * pre_gain, 0.0f, 4.0f)),
               cp_f32_to_f16(cp_clampf(sc1 * lut1 * pre_gain, 0.0f, 4.0f)),
               cp_f32_to_f16(cp_clampf(sc2 * lut2 * pre_gain, 0.0f, 4.0f)),
               cp_f32_to_f16(cp_clampf(ext * pre_gain, 0.0f, 4.0f)),
            };
            exp_crc ^= gb_crc32(want, sizeof(want));
            const uint16_t *g = got_rgba16f + (((size_t)z * wy + y) * wx + x) * 4u;
            for (int c = 0; c < 4; c++) {
               if (!cp_fp16_near(g[c], want[c], 4)) {
                  gb_log("volumetric_fog mismatch at (%u,%u,%u) ch %d: got 0x%04x (%.5f) want 0x%04x (%.5f)",
                         x, y, z, c, g[c], cp_f16_to_f32(g[c]), want[c], cp_f16_to_f32(want[c]));
                  chk->valid = false;
                  chk->expected = exp_crc;
                  return;
               }
            }
         }
      }
   }
   chk->expected = chk->crc;
}

/* ---- 2. compute.tiled_lighting ---- */

void
gb_cp_light_fill_inputs(float *depth_256x256_r32f, uint8_t *norm_256x256_rgba8,
                        uint8_t *albedo_256x256_rgba8, float *lights_16x2x4,
                        uint32_t *tile_masks, uint32_t tx, uint32_t ty, uint32_t seed)
{
   for (uint32_t y = 0; y < 256u; y++)
      for (uint32_t x = 0; x < 256u; x++) {
         uint32_t h = cp_hash(x * 29u + y * 509u + 7u);
         depth_256x256_r32f[(size_t)y * 256u + x] = 0.125f + (float)(h & 255u) * (0.75f / 256.0f);
         size_t idx = ((size_t)y * 256u + x) * 4u;
         norm_256x256_rgba8[idx + 0] = (uint8_t)(96u + (h & 63u));
         norm_256x256_rgba8[idx + 1] = (uint8_t)(96u + ((h >> 6) & 63u));
         norm_256x256_rgba8[idx + 2] = (uint8_t)(192u + ((h >> 12) & 63u));
         norm_256x256_rgba8[idx + 3] = (uint8_t)(48u + ((h >> 18) & 127u));
         albedo_256x256_rgba8[idx + 0] = (uint8_t)(64u + ((h >> 4) & 127u));
         albedo_256x256_rgba8[idx + 1] = (uint8_t)(64u + ((h >> 11) & 127u));
         albedo_256x256_rgba8[idx + 2] = (uint8_t)(64u + ((h >> 17) & 127u));
         albedo_256x256_rgba8[idx + 3] = 255u;
      }
   for (uint32_t i = 0; i < GB_CP_LIGHT_COUNT; i++) {
      float *lp = lights_16x2x4 + (size_t)i * 8u;
      float *lc = lp + 4u;
      lp[0] = ((float)((i * 5u + 2u) & 15u) + 0.5f) * (1.0f / 16.0f);
      lp[1] = ((float)((i * 9u + 3u) & 15u) + 0.5f) * (1.0f / 16.0f);
      lp[2] = 0.25f + (float)(i & 7u) * 0.0625f;
      lp[3] = 0.09f + (float)(i & 3u) * 0.04f;
      lc[0] = 0.35f + (float)(i & 7u) * 0.0625f;
      lc[1] = 0.30f + (float)((i * 3u) & 7u) * 0.0625f;
      lc[2] = 0.40f + (float)((i * 5u) & 7u) * 0.0625f;
      lc[3] = 0.25f + (float)(i & 3u) * 0.0625f;
   }
   for (uint32_t iy = 0; iy < ty; iy++)
      for (uint32_t ix = 0; ix < tx; ix++) {
         float cx = ((float)ix + 0.5f) / (float)tx;
         float cy = ((float)iy + 0.5f) / (float)ty;
         uint32_t m = 0u;
         for (uint32_t i = 0; i < GB_CP_LIGHT_COUNT; i++) {
            const float *lp = lights_16x2x4 + (size_t)i * 8u;
            float dx = cx - lp[0], dy = cy - lp[1];
            if (dx * dx + dy * dy < lp[3])
               m |= (1u << i);
         }
         m |= (1u << ((ix + iy + seed) & 7u));
         m |= (1u << ((ix * 3u + iy * 5u + seed + 8u) & 15u));
         tile_masks[(size_t)iy * tx + ix] = (m & 0x00ffffffu) | (((seed ^ ix ^ iy) & 0xffu) << 24);
      }
}

void
gb_cp_light_check(struct gb_check *chk, const uint16_t *got_rgba16f,
                  uint32_t w, uint32_t h, uint32_t steps, uint32_t seed,
                  const float *depth_256x256_r32f, const uint8_t *norm_256x256_rgba8,
                  const uint8_t *albedo_256x256_rgba8, const float *lights_16x2x4,
                  const uint32_t *tile_masks)
{
   (void)seed;
   size_t npix = (size_t)w * h;
   chk->done = true;
   chk->crc = gb_crc32(got_rgba16f, npix * 8u);
   chk->valid = true;

   /* Verify every pixel was written within the shader's clamped [0, 4] range. */
   for (size_t i = 0; i < npix * 4u; i++) {
      uint16_t v = got_rgba16f[i];
      uint16_t mag = v & 0x7fffu;
      if (mag > 0x4400u || ((v & 0x8000u) && mag != 0u)) {
         gb_log("tiled_lighting poison/out-of-range at half %zu: 0x%04x", i, v);
         chk->valid = false;
         chk->expected = 0;
         return;
      }
   }

   uint32_t tx = (w + 7u) >> 3;
   float inv_steps = 1.0f / (float)steps;
   for (uint32_t y = 0; y < h; y += 8u) {
      for (uint32_t x = 0; x < w; x += 8u) {
         uint32_t packed_mask = tile_masks[(size_t)(y >> 3) * tx + (x >> 3)];
         uint32_t tag = (packed_mask & 0xff000000u) >> 24;
         uint32_t lmask = packed_mask & 0x0000ffffu;

         size_t gi = ((size_t)(y & 255u) * 256u + (x & 255u));
         float gnr = (float)norm_256x256_rgba8[gi * 4u + 0] * (1.0f / 255.0f);
         float gng = (float)norm_256x256_rgba8[gi * 4u + 1] * (1.0f / 255.0f);
         float gnb = (float)norm_256x256_rgba8[gi * 4u + 2] * (1.0f / 255.0f);
         float gna = (float)norm_256x256_rgba8[gi * 4u + 3] * (1.0f / 255.0f);
         float alb0 = (float)albedo_256x256_rgba8[gi * 4u + 0] * (1.0f / 255.0f);
         float alb1 = (float)albedo_256x256_rgba8[gi * 4u + 1] * (1.0f / 255.0f);
         float alb2 = (float)albedo_256x256_rgba8[gi * 4u + 2] * (1.0f / 255.0f);
         float center_d = depth_256x256_r32f[gi];

         float nx = gnr * 2.0f - 1.0f, ny = gng * 2.0f - 1.0f, nz = gnb * 2.0f - 1.0f;
         float inv_n = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
         nx *= inv_n; ny *= inv_n; nz *= inv_n;
         float rough = cp_clampf(gna, 0.0625f, 1.0f);
         float pux = ((float)x + 0.5f) / (float)w;
         float puy = ((float)y + 0.5f) / (float)h;

         float r0x = (float)(x & 255u), r0y = (float)(y & 255u);
         float r1x = r0x + 3.0f, r1y = r0y + 1.0f;
         float r2x = r0x + 1.0f, r2y = r0y + 5.0f;
         float dir0x = 1.0f + nx * 2.0f, dir0y = 1.0f - ny * 2.0f;
         float dir1x = -1.0f + ny * 2.0f, dir1y = 2.0f + nx;
         float dir2x = 2.0f - nx, dir2y = -1.0f + nz * 2.0f;
         float hit0 = 0.0f, hit1 = 0.0f, hit2 = 0.0f, occ = 0.0f, refl = 0.0f;

         for (uint32_t s = 0; s < steps; s++) {
            r0x += dir0x; r0y += dir0y;
            r1x += dir1x; r1y += dir1y;
            r2x += dir2x; r2y += dir2y;
            float r3x = r0x + r1x * 0.5f, r3y = r0y + r1y * 0.5f;

            uint32_t x0 = (uint32_t)((int)floorf(r0x) & 255), y0 = (uint32_t)((int)floorf(r0y) & 255);
            uint32_t x1 = (uint32_t)((int)floorf(r1x) & 255), y1 = (uint32_t)((int)floorf(r1y) & 255);
            uint32_t x2 = (uint32_t)((int)floorf(r2x) & 255), y2 = (uint32_t)((int)floorf(r2y) & 255);
            uint32_t x3 = (uint32_t)((int)floorf(r3x) & 255), y3 = (uint32_t)((int)floorf(r3y) & 255);

            float d0 = depth_256x256_r32f[(size_t)y0 * 256u + x0];
            float d1 = depth_256x256_r32f[(size_t)y1 * 256u + x1];
            float d2 = depth_256x256_r32f[(size_t)y2 * 256u + x2];
            float d3 = depth_256x256_r32f[(size_t)y3 * 256u + x3];

            float thresh = center_d + (float)(s + 1u) * 0.015625f;
            hit0 += (d0 < thresh) ? 0.0625f : 0.0f;
            hit1 += (d1 < thresh) ? 0.0625f : 0.0f;
            hit2 += (d2 < thresh) ? 0.0625f : 0.0f;
            occ += fmaf(fabsf(d3 - center_d), 0.25f, 0.03125f);
            refl += (d0 + d1 + d2 - 3.0f * d3) * 0.0625f;
         }

         float ao = cp_clampf(1.0f - (hit0 + hit1 + hit2) * inv_steps, 0.125f, 1.0f);
         float lit0 = alb0 * (0.125f * ao);
         float lit1 = alb1 * (0.125f * ao);
         float lit2 = alb2 * (0.125f * ao);
         uint32_t bits = lmask;
         while (bits != 0u) {
            uint32_t li = (uint32_t)__builtin_ctz(bits);
            bits &= (bits - 1u);
            const float *lp = lights_16x2x4 + (size_t)li * 8u;
            const float *lc = lp + 4u;
            float lvx = lp[0] - pux, lvy = lp[1] - puy, lvz = lp[2] - center_d;
            float d2 = lvx * lvx + lvy * lvy + lvz * lvz + 0.0625f;
            float inv_d = 1.0f / sqrtf(d2);
            float ndl = nx * lvx * inv_d + ny * lvy * inv_d + nz * lvz * inv_d;
            if (ndl < 0.0f) ndl = 0.0f;
            float spec = fmaf(fabsf(ndl - rough), 0.5f, 0.25f);
            float f = lc[3] * ndl * spec / d2;
            lit0 += alb0 * lc[0] * f;
            lit1 += alb1 * lc[1] * f;
            lit2 += alb2 * lc[2] * f;
         }
         float rmod = 1.0f + cp_clampf(refl * inv_steps, -0.25f, 0.25f);
         float tb = (float)tag * (1.0f / 512.0f);
         uint16_t want[4] = {
            cp_f32_to_f16(cp_clampf(lit0 * rmod + tb, 0.0f, 4.0f)),
            cp_f32_to_f16(cp_clampf(lit1 * rmod + tb, 0.0f, 4.0f)),
            cp_f32_to_f16(cp_clampf(lit2 * rmod + tb, 0.0f, 4.0f)),
            cp_f32_to_f16(cp_clampf(occ * inv_steps, 0.0f, 4.0f)),
         };
         const uint16_t *g = got_rgba16f + ((size_t)y * w + x) * 4u;
         for (int c = 0; c < 4; c++) {
            if (!cp_fp16_near(g[c], want[c], 4)) {
               gb_log("tiled_lighting mismatch at (%u,%u) ch %d: got 0x%04x (%.5f) want 0x%04x (%.5f)",
                      x, y, c, g[c], cp_f16_to_f32(g[c]), want[c], cp_f16_to_f32(want[c]));
               chk->valid = false;
               chk->expected = 0;
               return;
            }
         }
      }
   }
   chk->expected = chk->crc;
}

/* ---- 3. render.gbuf_opaque ---- */

void
gb_cp_gbuf_fill_inputs(uint8_t *norm_64x64_rgba8, uint8_t *rough_64x64_rgba8,
                       uint8_t *albedo_64x64_rgba8)
{
   for (uint32_t y = 0; y < 64u; y++)
      for (uint32_t x = 0; x < 64u; x++) {
         uint32_t h = cp_hash(x * 41u + y * 97u + 13u);
         size_t i = ((size_t)y * 64u + x) * 4u;
         norm_64x64_rgba8[i + 0] = (uint8_t)(48u + (h & 127u));
         norm_64x64_rgba8[i + 1] = (uint8_t)(48u + ((h >> 7) & 127u));
         norm_64x64_rgba8[i + 2] = 255u;
         norm_64x64_rgba8[i + 3] = 255u;
         rough_64x64_rgba8[i + 0] = (uint8_t)(32u + ((h >> 14) & 191u));
         rough_64x64_rgba8[i + 1] = 0u;
         rough_64x64_rgba8[i + 2] = 0u;
         rough_64x64_rgba8[i + 3] = 255u;
         albedo_64x64_rgba8[i + 0] = (uint8_t)(40u + ((h >> 3) & 159u));
         albedo_64x64_rgba8[i + 1] = (uint8_t)(40u + ((h >> 10) & 159u));
         albedo_64x64_rgba8[i + 2] = (uint8_t)(40u + ((h >> 17) & 159u));
         albedo_64x64_rgba8[i + 3] = 255u;
      }
}

void
gb_cp_gbuf_check(struct gb_check *chk, const uint8_t *got_rt2_rgba8,
                 const uint16_t *got_rt3_rg16f, uint32_t w, uint32_t h,
                 uint32_t draws, uint32_t seed,
                 const uint8_t *norm_64x64_rgba8, const uint8_t *rough_64x64_rgba8,
                 const uint8_t *albedo_64x64_rgba8)
{
   /* Determine the winning (highest) draw_id for each of the 16x10 cells.
    * Since depth z = max(0.05, 0.95 - draw_id * 0.0005) is strictly non-increasing
    * with draw_id and depth test is LESS_OR_EQUAL, the latest draw covering a cell wins. */
   int32_t win[160];
   for (int i = 0; i < 160; i++)
      win[i] = -1;
   for (uint32_t d = 0; d < draws; d++) {
      uint32_t cell = d % 160u;
      uint32_t cx = cell & 15u;
      uint32_t cy = cell >> 4;
      for (uint32_t dy = 0; dy < 2u && cy + dy < 10u; dy++)
         for (uint32_t dx = 0; dx < 2u && cx + dx < 16u; dx++)
            win[(cy + dy) * 16u + (cx + dx)] = (int32_t)d;
   }

   size_t npix = (size_t)w * h;
   chk->done = true;
   chk->crc = gb_crc32(got_rt2_rgba8, npix * 4u) ^ gb_crc32(got_rt3_rg16f, npix * 4u);
   chk->valid = true;

   uint32_t cw = w / 16u, ch = h / 10u;
   float seed_bias = (float)(seed & 15u) * (1.0f / 64.0f);
   for (uint32_t cy = 0; cy < 10u; cy++) {
      for (uint32_t cx = 0; cx < 16u; cx++) {
         int32_t wd = win[cy * 16u + cx];
         /* Sample 4 interior pixels per cell (avoids any cell-boundary edge). */
         uint32_t xs[2] = {cx * cw + cw / 4u, cx * cw + (3u * cw) / 4u};
         uint32_t ys[2] = {cy * ch + ch / 4u, cy * ch + (3u * ch) / 4u};
         for (int iy = 0; iy < 2; iy++) {
            for (int ix = 0; ix < 2; ix++) {
               uint32_t px = xs[ix], py = ys[iy];
               size_t pidx = (size_t)py * w + px;
               const uint8_t *g2 = got_rt2_rgba8 + pidx * 4u;
               const uint16_t *g3 = got_rt3_rg16f + pidx * 2u;
               if (wd < 0) {
                  for (int c = 0; c < 4; c++) {
                     if (g2[c] != 0u) {
                        gb_log("gbuf_opaque uncovered pixel (%u,%u) ch %d: got %u want 0", px, py, c, g2[c]);
                        chk->valid = false;
                        return;
                     }
                  }
                  continue;
               }
               uint32_t d = (uint32_t)wd;
               uint32_t mat_flags = (d + seed) & 3u;
               uint32_t tx = (px + d * 3u) & 63u;
               uint32_t ty = (py + d * 5u) & 63u;
               size_t ti = ((size_t)ty * 64u + tx) * 4u;
               float nmx = (float)norm_64x64_rgba8[ti + 0] * (1.0f / 255.0f);
               float nmy = (float)norm_64x64_rgba8[ti + 1] * (1.0f / 255.0f);
               float rough = (float)rough_64x64_rgba8[ti + 0] * (1.0f / 255.0f);
               float alb0 = (float)albedo_64x64_rgba8[ti + 0] * (1.0f / 255.0f);
               float alb1 = (float)albedo_64x64_rgba8[ti + 1] * (1.0f / 255.0f);
               float alb2 = (float)albedo_64x64_rgba8[ti + 2] * (1.0f / 255.0f);

               float mod = fmaf(fabsf(nmx - 0.5f), 1.5f, 0.25f) * (rough + 0.125f);
               float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
               if (mat_flags & 1u) {
                  t0 = alb0 * (mod * 0.5f) + nmy * 0.125f;
                  t1 = alb1 * (mod * 0.5f) + nmy * 0.125f;
                  t2 = alb2 * (mod * 0.5f) + nmy * 0.125f;
               }
               uint8_t want2[4] = {
                  cp_unorm8(alb0 * 0.5f + t0 * 0.5f + seed_bias),
                  cp_unorm8(alb1 * 0.5f + t1 * 0.5f + mod * 0.25f),
                  cp_unorm8(alb2 * 0.5f + t2 * 0.5f),
                  cp_unorm8(rough * 0.5f + nmy * 0.25f),
               };
               for (int c = 0; c < 4; c++) {
                  if (abs((int)g2[c] - (int)want2[c]) > 2) {
                     gb_log("gbuf_opaque rt2 mismatch at (%u,%u) ch %d: got %u want %u",
                            px, py, c, g2[c], want2[c]);
                     chk->valid = false;
                     return;
                  }
               }
               uint16_t want3[2] = {
                  cp_f32_to_f16(cp_clampf(rough + 0.0625f, 0.0f, 1.0f)),
                  cp_f32_to_f16(cp_clampf(mod * 0.75f + seed_bias, 0.0f, 2.0f)),
               };
               for (int c = 0; c < 2; c++) {
                  if (!cp_fp16_near(g3[c], want3[c], 4)) {
                     gb_log("gbuf_opaque rt3 mismatch at (%u,%u) ch %d: got 0x%04x want 0x%04x",
                            px, py, c, g3[c], want3[c]);
                     chk->valid = false;
                     return;
                  }
               }
            }
         }
      }
   }
   chk->expected = chk->crc;
}

/* ---- 4. render.depth_clear_load ---- */

void
gb_cp_depth_check_d32f(struct gb_check *chk, const float *got, uint32_t w, uint32_t h,
                       float quad_z, float clear_z)
{
   size_t npix = (size_t)w * h;
   chk->done = true;
   chk->crc = gb_crc32(got, npix * sizeof(float));
   chk->valid = true;
   uint32_t hw = w / 2u, hh = h / 2u;
   for (uint32_t y = 0; y < h; y++) {
      for (uint32_t x = 0; x < w; x++) {
         float want = (x < hw && y < hh) ? quad_z : clear_z;
         float g = got[(size_t)y * w + x];
         if (!isfinite(g) || fabsf(g - want) > 1e-5f) {
            gb_log("depth_clear_load d32f mismatch at (%u,%u): got %.6f want %.6f", x, y, g, want);
            chk->valid = false;
            return;
         }
      }
   }
   chk->expected = chk->crc;
}

void
gb_cp_depth_check_d16(struct gb_check *chk, const uint16_t *got, uint32_t w, uint32_t h,
                      float quad_z, float clear_z)
{
   size_t npix = (size_t)w * h;
   chk->done = true;
   chk->crc = gb_crc32(got, npix * sizeof(uint16_t));
   chk->valid = true;
   uint32_t hw = w / 2u, hh = h / 2u;
   int want_q = (int)(cp_clampf(quad_z, 0.0f, 1.0f) * 65535.0f + 0.5f);
   int want_c = (int)(cp_clampf(clear_z, 0.0f, 1.0f) * 65535.0f + 0.5f);
   for (uint32_t y = 0; y < h; y++) {
      for (uint32_t x = 0; x < w; x++) {
         int want = (x < hw && y < hh) ? want_q : want_c;
         int g = (int)got[(size_t)y * w + x];
         if (abs(g - want) > 2) {
            gb_log("depth_clear_load d16 mismatch at (%u,%u): got %d want %d", x, y, g, want);
            chk->valid = false;
            return;
         }
      }
   }
   chk->expected = chk->crc;
}

/* ---- 5. render.disjoint_att_barriers ---- */

void
gb_cp_disjoint_color(uint32_t pass_idx, uint32_t seed, int cdm_feed, float rgba[4])
{
   if (cdm_feed) {
      rgba[0] = (float)(((seed + pass_idx * 3u) & 31u) + 1u) * (1.0f / 32.0f);
      rgba[1] = (float)(((seed * 3u + pass_idx * 5u) & 31u) + 1u) * (1.0f / 32.0f);
      rgba[2] = (float)(((seed * 7u + pass_idx) & 31u) + 1u) * (1.0f / 32.0f);
      rgba[3] = 1.0f;
   } else {
      rgba[0] = (float)(((seed + pass_idx * 5u) & 31u) + 1u) * (1.0f / 32.0f);
      rgba[1] = (float)(((seed * 2u + pass_idx * 3u) & 31u) + 1u) * (1.0f / 32.0f);
      rgba[2] = (float)(((pass_idx * 7u + 3u) & 31u) + 1u) * (1.0f / 32.0f);
      rgba[3] = 1.0f;
   }
}

void
gb_cp_disjoint_uab_texel(uint32_t slot, uint8_t rgba[4])
{
   static const uint8_t vals[4][4] = {
      {64, 128, 192, 255},
      {192, 64, 128, 255},
      {128, 192, 64, 255},
      {96, 160, 224, 255},
   };
   memcpy(rgba, vals[slot & 3u], 4);
}

void
gb_cp_disjoint_check_rgba8(struct gb_check *chk, const uint8_t *got, uint32_t w, uint32_t h,
                           const float expect_rgba[4], int tol)
{
   uint8_t want[4] = {
      cp_unorm8(expect_rgba[0]),
      cp_unorm8(expect_rgba[1]),
      cp_unorm8(expect_rgba[2]),
      cp_unorm8(expect_rgba[3]),
   };
   size_t npix = (size_t)w * h;
   chk->done = true;
   chk->crc = gb_crc32(got, npix * 4u);
   chk->valid = true;
   for (size_t i = 0; i < npix; i++) {
      const uint8_t *p = got + i * 4u;
      for (int c = 0; c < 4; c++) {
         if (abs((int)p[c] - (int)want[c]) > tol) {
            gb_log("disjoint_att_barriers mismatch at pixel %zu ch %d: got %u want %u",
                   i, c, p[c], want[c]);
            chk->valid = false;
            return;
         }
      }
   }
   chk->expected = chk->crc;
}
