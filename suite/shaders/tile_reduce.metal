// SPDX-License-Identifier: GPL-2.0-only
// compute.tile_reduce: MSL twin of tile_reduce.glsl, one kernel per tile size. Each tile x tile
// threadgroup reduces its texels to (min, max, sum) through threadgroup memory in log2(tile * tile)
// barrier-separated stages, lower thread first; thread 0 writes the tile's result.
#include <metal_stdlib>
using namespace metal;

struct TileReducePC {
   uint2 size;
};

template <uint T>
static inline void tile_reduce_body(texture2d<uint, access::read> src, texture2d<uint, access::write> dst,
                                    constant TileReducePC &pc, uint2 gid, uint lid, uint2 wg,
                                    threadgroup uint *pairs, threadgroup uint *sums)
{
   if (all(gid < pc.size)) {
      uint v = src.read(gid).r;
      pairs[2u * lid] = v;
      pairs[2u * lid + 1u] = v;
      sums[lid] = v;
   } else {
      pairs[2u * lid] = 0xffffffffu;
      pairs[2u * lid + 1u] = 0u;
      sums[lid] = 0u;
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for (uint s = T * T / 2u; s > 0u; s >>= 1u) {
      if (lid < s) {
         pairs[2u * lid] = min(pairs[2u * lid], pairs[2u * (lid + s)]);
         pairs[2u * lid + 1u] = max(pairs[2u * lid + 1u], pairs[2u * (lid + s) + 1u]);
         sums[lid] = sums[lid] + sums[lid + s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
   }
   if (lid < 1u)
      dst.write(uint4(pairs[0], pairs[1], sums[0], 0u), wg);
}

#define TILE_REDUCE_KERNEL(T)                                                                     \
   kernel void tile_reduce##T##_main(texture2d<uint, access::read> src [[texture(0)]],            \
                                     texture2d<uint, access::write> dst [[texture(1)]],           \
                                     constant TileReducePC &pc [[buffer(0)]],                     \
                                     uint2 gid [[thread_position_in_grid]],                       \
                                     uint lid [[thread_index_in_threadgroup]],                    \
                                     uint2 wg [[threadgroup_position_in_grid]])                   \
   {                                                                                              \
      threadgroup uint pairs[2 * T * T];                                                          \
      threadgroup uint sums[T * T];                                                               \
      tile_reduce_body<T>(src, dst, pc, gid, lid, wg, pairs, sums);                               \
   }

TILE_REDUCE_KERNEL(8)
TILE_REDUCE_KERNEL(16)
TILE_REDUCE_KERNEL(32)
