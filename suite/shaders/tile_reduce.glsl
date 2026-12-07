// SPDX-License-Identifier: GPL-2.0-only
// compute.tile_reduce body, included by tile_reduce{8,16,32}.comp with TILE defined. One TILE x TILE
// workgroup per tile reduces its texels to (min, max, sum) through shared memory in log2(TILE * TILE)
// barrier-separated stages, lower lane first, and lane 0 writes the tile's result. The shape of the
// per-frame tile reduction in GTA V Enhanced (16 x 16, unsigned min and max through an interleaved
// pair array, sum through a scalar array, texels read with texelFetch behind an all() bounds test,
// one image store); keep it this way so a compiler can recognise it. MSL twin: tile_reduce.metal.

#define N (TILE * TILE)
layout(local_size_x = TILE, local_size_y = TILE) in;
layout(set = 0, binding = 0) uniform usampler2D src;
layout(set = 0, binding = 1, rgba32ui) uniform writeonly uimage2D dst;
layout(push_constant) uniform PC { uvec2 size; } pc;

shared uint pairs[2 * N];
shared uint sums[N];

#define STAGE(S)                                                              \
   if (lid < (S)) {                                                           \
      pairs[2u * lid] = min(pairs[2u * lid], pairs[2u * (lid + (S))]);        \
      pairs[2u * lid + 1u] = max(pairs[2u * lid + 1u], pairs[2u * (lid + (S)) + 1u]); \
      sums[lid] = sums[lid] + sums[lid + (S)];                                \
   }                                                                          \
   barrier();

void main()
{
   uint lid = gl_LocalInvocationIndex;
   uvec2 gid = gl_GlobalInvocationID.xy;
   if (all(lessThan(gid, pc.size))) {
      uint v = texelFetch(src, ivec2(gid), 0).r;
      pairs[2u * lid] = v;
      pairs[2u * lid + 1u] = v;
      sums[lid] = v;
   } else {
      pairs[2u * lid] = 0xffffffffu;
      pairs[2u * lid + 1u] = 0u;
      sums[lid] = 0u;
   }
   barrier();
#if N > 512
   STAGE(512u)
#endif
#if N > 256
   STAGE(256u)
#endif
#if N > 128
   STAGE(128u)
#endif
#if N > 64
   STAGE(64u)
#endif
   STAGE(32u)
   STAGE(16u)
   STAGE(8u)
   STAGE(4u)
   STAGE(2u)
   STAGE(1u)
   if (lid < 1u)
      imageStore(dst, ivec2(gl_WorkGroupID.xy), uvec4(pairs[0], pairs[1], sums[0], 0u));
}
