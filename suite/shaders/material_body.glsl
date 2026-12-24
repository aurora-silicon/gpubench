// SPDX-License-Identifier: GPL-2.0-only
// The work of render.material, shared by material.frag and its CPU reference in tests_material.c.
// Integers only, so both give the same bits. The including file defines U, a cast to 32-bit unsigned, and DX, DY and DZ, which read one
// component of an entry of the 1024-entry constant table.
//
// PER_PIXEL: 320 values every pixel needs. Each is one addition to a constant, more than a preamble can keep.
// CHAIN: three constant loads, each with the index the one before returned, then math that differs per pixel.
// FEATURE: ifs three deep, all on constants, with 2, 4 and 8 chains.
#define K1(i) h = (h ^ (scale + 2654435761u * (U(i) + 1u))) * 5u;
#define K8(i) K1(i) K1(i + 1) K1(i + 2) K1(i + 3) K1(i + 4) K1(i + 5) K1(i + 6) K1(i + 7)
#define K64(i) K8(i) K8(i + 8) K8(i + 16) K8(i + 24) K8(i + 32) K8(i + 40) K8(i + 48) K8(i + 56)
#define PER_PIXEL K64(0) K64(64) K64(128) K64(192) K64(256)

#define CHAIN(i) h = (h ^ DZ(DY(DX(64 + (i))))) * 2246822519u; h ^= h >> 13u; h = h * 33u + (h >> 7u); h ^= h << 3u;
#define CHAIN2(i) CHAIN(i) CHAIN(i + 1)
#define CHAIN4(i) CHAIN2(i) CHAIN2(i + 2)
#define CHAIN8(i) CHAIN4(i) CHAIN4(i + 4)
#define FEATURE(f) \
   if (DX(4 + 4 * (f)) != 0u) { \
      CHAIN2(16 * (f)) \
      if (DX(5 + 4 * (f)) != 0u) { \
         CHAIN4(16 * (f) + 2) \
         if (DX(6 + 4 * (f)) != 0u) { \
            CHAIN8(16 * (f) + 6) \
         } \
         h += 77u; \
      } \
      h ^= h >> 11u; \
   }
#define MATERIAL PER_PIXEL FEATURE(0) FEATURE(1) FEATURE(2) FEATURE(3) FEATURE(4) FEATURE(5)
