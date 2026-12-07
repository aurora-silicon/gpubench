// SPDX-License-Identifier: GPL-2.0-only
#include "gb_games_ref.h"
#include "gb_common.h"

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
