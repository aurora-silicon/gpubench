// SPDX-License-Identifier: GPL-2.0-only
/* Host unit tests for rt.rayflags geometry generation, overlap bounds, and analytic verification. */
#include "../common/params.h"
#include "../common/rayflags.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                              \
   do {                                                                                          \
      if (!(cond)) {                                                                             \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
         return 1;                                                                               \
      }                                                                                          \
   } while (0)

static float plane_t(uint32_t layers, uint32_t k, float x)
{
   float tilt = (float)layers * RT_RF_DZ;
   return RT_RF_Z0 + (float)k * RT_RF_DZ + tilt * (x + 1.0f);
}

static float ray_x(const rt_rayflags_pc *pc, uint32_t id)
{
   uint32_t gx = id % pc->width;
   return 0.05f + ((float)gx + 0.5f) / (float)pc->width * 0.90f;
}

static int test_geometry_and_overlap(void)
{
   const uint32_t layers = 32;
   float *back = NULL, *front = NULL;
   uint32_t nb = 0, nf = 0;
   CHECK(rt_rayflags_gen_blas(layers, 0, &back, &nb) == 0);
   CHECK(rt_rayflags_gen_blas(layers, 1, &front, &nf) == 0);
   CHECK(nb == (layers / RT_RF_INSTANCES) * RT_RF_TRIS_PER_LAYER);
   CHECK(nf == nb);

   /* Verify winding sign: front-facing triangles have normal toward ray origin (-z, cz < 0). */
   for (uint32_t i = 0; i < nb; i++) {
      const float *a = front + i * 9;
      float e1x = a[3] - a[0], e1y = a[4] - a[1];
      float e2x = a[6] - a[0], e2y = a[7] - a[1];
      float cz_front = e1x * e2y - e1y * e2x;
      CHECK(cz_front < 0.0f);

      const float *b = back + i * 9;
      e1x = b[3] - b[0]; e1y = b[4] - b[1];
      e2x = b[6] - b[0]; e2y = b[7] - b[1];
      float cz_back = e1x * e2y - e1y * e2x;
      CHECK(cz_back > 0.0f);
   }

   /* Verify overlapping Z-AABB invariant: z_min(layers - 1) < t_0(x=0.05). */
   float z_min_last = RT_RF_Z0 + (float)(layers - 1u) * RT_RF_DZ;
   float t0_left = plane_t(layers, 0, 0.05f);
   CHECK(z_min_last < t0_left);

   free(back);
   free(front);
   return 0;
}

static int test_validation(void)
{
   CHECK(rt_rayflags_validate(4, 1) == 0);
   CHECK(rt_rayflags_validate(32, 262144) == 0);
   CHECK(rt_rayflags_validate(128, 1024) == 0);
   CHECK(rt_rayflags_validate(0, 1024) != 0);
   CHECK(rt_rayflags_validate(6, 1024) != 0);
   CHECK(rt_rayflags_validate(132, 1024) != 0);
   CHECK(rt_rayflags_validate(32, 0) != 0);
   CHECK(rt_rayflags_find("bogus") == NULL);
   CHECK(rt_rayflags_find(NULL) == NULL);
   return 0;
}

static int test_verifier_all_kinds(void)
{
   static const char *names[] = {
      "opaque_first_cull_back", "opaque_cull_back", "opaque_cull_front", "opaque_first",
      "cull_no_opaque_cull_back", "dynamic_flags", "opaque_none", "anyhit_fallback"};
   const uint32_t layers = 32;
   const uint32_t nrays = 2048;
   float *t = malloc((size_t)nrays * sizeof(float));
   CHECK(t != NULL);

   for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
      const rt_rayflags_spec *spec = rt_rayflags_find(names[i]);
      CHECK(spec != NULL);
      rt_rayflags_pc pc;
      rt_rayflags_init_pc(spec, layers, nrays, &pc);

      /* Populate exact valid hits (including non-nearest allowed layers for terminate_first). */
      for (uint32_t id = 0; id < nrays; id++) {
         if (id >= pc.nhit) {
            t[id] = -1.0f;
            continue;
         }
         float x = ray_x(&pc, id);
         uint32_t k = 0;
         switch (spec->kind) {
         case RT_RF_OPAQUE_FIRST_CULL_BACK: k = 1u + 2u * (id % (layers / 2u)); break;
         case RT_RF_OPAQUE_CULL_BACK: k = 1u; break;
         case RT_RF_OPAQUE_CULL_FRONT: k = 0u; break;
         case RT_RF_OPAQUE_FIRST: k = id % layers; break;
         case RT_RF_CULL_NO_OPAQUE_CULL_BACK: k = 3u; break;
         case RT_RF_DYNAMIC_FLAGS: k = ((id & 1u) ? 1u : 0u) + 2u * ((id / 2u) % (layers / 2u)); break;
         case RT_RF_OPAQUE_NONE: k = 0u; break;
         case RT_RF_ANYHIT_FALLBACK: k = (id & 1u) == 0u ? 1u : 3u; break;
         default: break;
         }
         t[id] = plane_t(layers, k, x);
      }

      rt_rayflags_check chk1, chk2;
      rt_rayflags_verify(spec, layers, &pc, t, &chk1);
      rt_rayflags_verify(spec, layers, &pc, t, &chk2);
      CHECK(chk1.mismatches == 0);
      CHECK(chk1.checked > nrays / 2u);
      CHECK(chk1.hits == chk1.expected_hits);
      CHECK(chk1.crc == chk2.crc);

      /* Inject a culled-layer / wrong-layer hit and confirm verifier catches it. */
      if (spec->kind == RT_RF_OPAQUE_FIRST_CULL_BACK || spec->kind == RT_RF_OPAQUE_CULL_BACK) {
         t[0] = plane_t(layers, 0u, ray_x(&pc, 0)); /* back-facing layer 0 must fail */
      } else if (spec->kind == RT_RF_CULL_NO_OPAQUE_CULL_BACK) {
         t[0] = plane_t(layers, 1u, ray_x(&pc, 0)); /* non-opaque front layer 1 must fail */
      } else if (spec->kind == RT_RF_DYNAMIC_FLAGS) {
         t[0] = plane_t(layers, 1u, ray_x(&pc, 0)); /* even id culls front, so layer 1 must fail */
      } else {
         t[0] = -1.0f; /* unexpected miss must fail */
      }
      rt_rayflags_verify(spec, layers, &pc, t, &chk1);
      CHECK(chk1.mismatches == 1);

      /* NaN poison must also be rejected as a mismatch. */
      t[0] = NAN;
      rt_rayflags_verify(spec, layers, &pc, t, &chk1);
      CHECK(chk1.mismatches == 1);
   }

   free(t);
   return 0;
}

static int test_cli_parse(void)
{
   char *argv[] = {"gpubench-rt-vk", "--test", "rt.rayflags", "--param", "kind=dynamic_flags",
                   "--param", "layers=64", "--param", "rays=131072", "--depths", "1,4"};
   rt_params p;
   rt_run r;
   CHECK(rt_parse(&p, &r, (int)(sizeof(argv) / sizeof(argv[0])), argv, "gpubench-rt-vk") == 0);
   CHECK(r.test == RT_TEST_RAYFLAGS);
   CHECK(strcmp(p.kind, "dynamic_flags") == 0);
   CHECK(p.layers == 64u);
   CHECK(p.rays == 131072u);
   CHECK(r.ndepths == 2u && r.depths[0] == 1u && r.depths[1] == 4u);
   return 0;
}

int main(void)
{
   if (test_geometry_and_overlap()) return 1;
   if (test_validation()) return 1;
   if (test_verifier_all_kinds()) return 1;
   if (test_cli_parse()) return 1;
   puts("test_rayflags: PASS");
   return 0;
}
