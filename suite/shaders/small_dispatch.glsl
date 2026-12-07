// SPDX-License-Identifier: GPL-2.0-only
// compute.small_dispatches: one 32-thread workgroup shape dispatched many times back to back, as GTA V
// Enhanced's per-frame skinning compute is (about 300 dispatches of 1..147 workgroups each, no barriers
// between them). PRE statements read only the uniform buffer, so a driver may compute them once per
// dispatch (a preamble) instead of per thread. The uniform buffer holds small integers, so every result
// is exact in fp32 and the output can be checked word for word.
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) uniform U { vec4 v[64]; } u;
layout(set = 0, binding = 1) buffer O { uint data[]; } o;
layout(push_constant) uniform P { uint base; uint seed; } pc;

#define S(i) acc = fma(u.v[(i) & 63].x, u.v[((i) * 5 + 3) & 63].y, acc + u.v[((i) * 11 + 7) & 63].z);
#define S4(i) S(i) S((i) + 1) S((i) + 2) S((i) + 3)
#define S16(i) S4(i) S4((i) + 4) S4((i) + 8) S4((i) + 12)
#define S64(i) S16(i) S16((i) + 16) S16((i) + 32) S16((i) + 48)

void main()
{
   uint gid = gl_GlobalInvocationID.x;
   float acc = 0.0;
#if PRE >= 32
   S16(0) S16(16)
#endif
#if PRE >= 128
   S64(32) S16(96) S16(112)
#endif
   o.data[pc.base + gid] = gid * 3u + pc.seed + uint(acc);
}
