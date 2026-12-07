// SPDX-License-Identifier: GPL-2.0-only
// compute.small_dispatches: MSL twin of small_dispatch.glsl, one kernel per `pre` (0, 32, 128).
// The PRE statements read only the uniform buffer, so a compiler may compute them once per
// dispatch. The uniform buffer holds small integers, so every result is exact in fp32.
#include <metal_stdlib>
using namespace metal;

struct SmallDispatchPC {
   uint base;
   uint seed;
};

#define SD_S(i) acc = fma(u[(i) & 63].x, u[((i) * 5 + 3) & 63].y, acc + u[((i) * 11 + 7) & 63].z);
#define SD_S4(i) SD_S(i) SD_S((i) + 1) SD_S((i) + 2) SD_S((i) + 3)
#define SD_S16(i) SD_S4(i) SD_S4((i) + 4) SD_S4((i) + 8) SD_S4((i) + 12)
#define SD_S64(i) SD_S16(i) SD_S16((i) + 16) SD_S16((i) + 32) SD_S16((i) + 48)

kernel void small_dispatch_p0_main(constant float4 *u [[buffer(0)]], device uint *o [[buffer(1)]],
                                   constant SmallDispatchPC &pc [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
   float acc = 0.0f;
   o[pc.base + gid] = gid * 3u + pc.seed + uint(acc);
}

kernel void small_dispatch_p32_main(constant float4 *u [[buffer(0)]], device uint *o [[buffer(1)]],
                                    constant SmallDispatchPC &pc [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
   float acc = 0.0f;
   SD_S16(0) SD_S16(16)
   o[pc.base + gid] = gid * 3u + pc.seed + uint(acc);
}

kernel void small_dispatch_p128_main(constant float4 *u [[buffer(0)]], device uint *o [[buffer(1)]],
                                     constant SmallDispatchPC &pc [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
   float acc = 0.0f;
   SD_S16(0) SD_S16(16) SD_S64(32) SD_S16(96) SD_S16(112)
   o[pc.base + gid] = gid * 3u + pc.seed + uint(acc);
}

#undef SD_S64
#undef SD_S16
#undef SD_S4
#undef SD_S
