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
