// SPDX-License-Identifier: GPL-2.0-only
/* CPU reference of the rt.scene census frame (see rtcheck.h). Mirrors shaders/deform.comp (water at
 * t = 0), the G-buffer (primary visibility, back faces culled except on the two-sided sails, alpha
 * holes) and shaders/rtshade.glsl (shadow and reflection rays, roughness jitter, bounces), traced in
 * double precision against per-mesh BVHs under the frame-0 instance transforms. The geometry comes
 * from common/scene_ref.c, the scene generator built the same way on every platform. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#include "rtcheck.h"
#include "util.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LEAF 4
#define STACK 128
#define NVAR 5
#define D_PRIMARY 1e-5   /* primary ray nudge, radians (raster vs ray differences are ~1e-6) */
#define D_NORMAL 2e-3    /* surface normal nudge, radians: ~5x the RGBA16F G-buffer normal error */
#define D_HIT 2e-4       /* hit normal nudge, radians */
#define MAX_MISMATCH 0.01   /* fraction of compared samples, rays and hits allowed to differ (plus one each) */
#define RAY_TOL 0.10        /* ray counters vs the sample estimate: relative ... */
#define RAY_ABS 0.005       /* ... plus this many rays per pixel */
#define REFL_TOL 0.03       /* reflective-pixel fraction vs the sample estimate, absolute */
#define INST_BITS 0x3fffffffu
#define SHADOW_BITS 0xc0000000u

typedef struct bnode {
   float lo[3], hi[3];
   uint32_t a, n;   /* leaf: n triangles from order[a]; internal (n == UINT32_MAX): children a, a + 1 */
} bnode;

typedef struct cmesh {
   const rt_vertex *v;
   const uint32_t *idx;
   uint32_t ntris;
   int alpha, cull;   /* alpha-tested; back faces culled by the raster pass */
   bnode *nodes;
   uint32_t nnodes;
   uint32_t *order;
} cmesh;

typedef struct cinst {
   uint32_t mesh, flags;
   double m[12], inv[12];
   double lo[3], hi[3];
   double refl, rough;   /* params.x; params.y as the RGBA8 G-buffer stores it */
} cinst;

typedef struct prec {
   uint32_t hdr, cnt, a[RT_CHECK_RAYS], b[RT_CHECK_RAYS];   /* the record as the shader writes it */
   uint32_t n[3];                                           /* uncapped ray counts */
} prec;

typedef struct sref {
   prec r;
   uint32_t mhdr, mcnt, ma[RT_CHECK_RAYS], mb[RT_CHECK_RAYS];   /* compared bits */
} sref;

struct rt_check {
   uint32_t w, h, sx, sy, gx, gy, n;
   rt_scene ref;   /* the reference geometry (common/scene_ref.c) */
   int exe_geometry;   /* the reference's structure differed: traced on the executor's scene instead */
   rt_vertex *verts;
   cmesh *mesh;
   uint32_t nmesh;
   cinst *inst;
   uint32_t ninst;
   double eye[3], fwd[3], right[3], up[3], rhat[3], uhat[3], sun[3];
   double tmax, eps;
   int shadows;
   uint32_t rpp, bounces;
   sref *refs;
   double est[3], refl_est;
   uint32_t crc;
};

/* common/scene_ref.c */
void rt_scene_ref_build(rt_scene *s, const rt_params *p);
void rt_scene_ref_free(rt_scene *s);
void rt_scene_ref_xform(const rt_scene *s, uint32_t i, float t, rt_xform *out);
void rt_scene_ref_camera(const rt_scene *s, uint32_t frame, float aspect, float eye[3], float fwd[3], float right[3],
                         float up[3]);
void rt_scene_ref_frame_ubo(const rt_scene *s, const rt_params *p, uint32_t frame, int flip_y, int count_rays,
                            rt_frame_ubo *u);

typedef struct hit_t {
   double t, u, v;
   uint32_t inst, prim;
} hit_t;

/* ---------------- vectors ---------------- */

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static void cross3(double *r, const double *a, const double *b)
{
   double x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
   r[0] = x; r[1] = y; r[2] = z;
}
static void norm3(double *a)
{
   double l = sqrt(dot3(a, a));
   if (l > 0) { a[0] /= l; a[1] /= l; a[2] /= l; }
}
static void madd(double *r, const double *a, double s, const double *b)
{
   for (int k = 0; k < 3; k++) r[k] = a[k] + s * b[k];
}
static void reflect3(double *r, const double *i, const double *n)
{
   double k = 2.0 * dot3(n, i);
   for (int q = 0; q < 3; q++) r[q] = i[q] - k * n[q];
}
static void xpoint(const double *m, const double *p, double *r)
{
   for (int k = 0; k < 3; k++) r[k] = m[k * 4] * p[0] + m[k * 4 + 1] * p[1] + m[k * 4 + 2] * p[2] + m[k * 4 + 3];
}
static void xdir(const double *m, const double *d, double *r)
{
   for (int k = 0; k < 3; k++) r[k] = m[k * 4] * d[0] + m[k * 4 + 1] * d[1] + m[k * 4 + 2] * d[2];
}

static void inv34(const double *m, double *r)
{
   double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
   double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
   double id = 1.0 / (a * A + b * B + c * C);
   r[0] = A * id; r[1] = -(b * i - c * h) * id; r[2] = (b * f - c * e) * id;
   r[4] = B * id; r[5] = (a * i - c * g) * id;  r[6] = -(a * f - c * d) * id;
   r[8] = C * id; r[9] = -(a * h - b * g) * id; r[10] = (a * e - b * d) * id;
   for (int k = 0; k < 3; k++) r[k * 4 + 3] = -(r[k * 4] * m[3] + r[k * 4 + 1] * m[7] + r[k * 4 + 2] * m[11]);
}

/* ---------------- shader twins (common.glsl) ---------------- */

static uint32_t pcg(uint32_t v)
{
   uint32_t state = v * 747796405u + 2891336453u;
   uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
   return (word >> 22u) ^ word;
}

static float u01(uint32_t *s)
{
   *s = pcg(*s);
   return (float)(*s >> 8) * (1.0f / 16777216.0f);
}

static void rand_dir(uint32_t *s, double *o)
{
   float z = u01(s) * 2.0f - 1.0f;
   float a = u01(s) * (2.0f * 3.14159265358979f);
   double r = sqrt(fmax(0.0, 1.0 - (double)z * z));
   o[0] = r * cos(a);
   o[1] = r * sin(a);
   o[2] = z;
}

static int alpha_hole(double u, double v)
{
   double fu = u * 6.0 - floor(u * 6.0) - 0.5, fv = v * 10.0 - floor(v * 10.0) - 0.5;
   return fu * fu + fv * fv < 0.09;
}

/* ---------------- BVH ---------------- */

static const float *vpos(const cmesh *m, uint32_t k) { return &m->v[k].px; }

static float cen(const cmesh *m, uint32_t t, int ax)
{
   const uint32_t *i = m->idx + 3 * (size_t)t;
   return vpos(m, i[0])[ax] + vpos(m, i[1])[ax] + vpos(m, i[2])[ax];
}

/* Partially sorts o[0, n) so that o[k] has the k-th smallest centroid along ax. */
static void nth(const cmesh *m, uint32_t *o, int64_t n, int64_t k, int ax)
{
   int64_t lo = 0, hi = n - 1;
   while (lo < hi) {
      float piv = cen(m, o[(lo + hi) / 2], ax);
      int64_t i = lo, j = hi;
      while (i <= j) {
         while (cen(m, o[i], ax) < piv) i++;
         while (cen(m, o[j], ax) > piv) j--;
         if (i <= j) {
            uint32_t t = o[i];
            o[i] = o[j];
            o[j] = t;
            i++;
            j--;
         }
      }
      if (k <= j) hi = j;
      else if (k >= i) lo = i;
      else break;
   }
}

static void build(cmesh *m, uint32_t ni, uint32_t a, uint32_t n)
{
   bnode *nd = &m->nodes[ni];
   float clo[3] = {INFINITY, INFINITY, INFINITY}, chi[3] = {-INFINITY, -INFINITY, -INFINITY};
   for (int k = 0; k < 3; k++) {
      nd->lo[k] = INFINITY;
      nd->hi[k] = -INFINITY;
   }
   for (uint32_t q = a; q < a + n; q++) {
      const uint32_t *i = m->idx + 3 * (size_t)m->order[q];
      for (int c = 0; c < 3; c++) {
         const float *p = vpos(m, i[c]);
         for (int k = 0; k < 3; k++) {
            if (p[k] < nd->lo[k]) nd->lo[k] = p[k];
            if (p[k] > nd->hi[k]) nd->hi[k] = p[k];
         }
      }
      for (int k = 0; k < 3; k++) {
         float cc = cen(m, m->order[q], k);
         if (cc < clo[k]) clo[k] = cc;
         if (cc > chi[k]) chi[k] = cc;
      }
   }
   int ax = 0;
   for (int k = 1; k < 3; k++) if (chi[k] - clo[k] > chi[ax] - clo[ax]) ax = k;
   if (n <= LEAF || !(chi[ax] > clo[ax])) {
      nd->a = a;
      nd->n = n;
      return;
   }
   uint32_t mid = n / 2;
   nth(m, m->order + a, n, mid, ax);
   uint32_t c = m->nnodes;
   m->nnodes += 2;
   nd->a = c;
   nd->n = UINT32_MAX;
   build(m, c, a, mid);
   build(m, c + 1, a + mid, n - mid);
}

static int mesh_build(cmesh *m)
{
   m->nodes = malloc(sizeof(bnode) * (2 * (size_t)m->ntris + 1));
   m->order = malloc(sizeof(uint32_t) * ((size_t)m->ntris + 1));
   if (!m->nodes || !m->order) return -1;
   for (uint32_t t = 0; t < m->ntris; t++) m->order[t] = t;
   m->nnodes = 1;
   build(m, 0, 0, m->ntris);
   return 0;
}

static int box(const float *lo, const float *hi, const double *o, const double *id, double tmax)
{
   double t0 = 0.0, t1 = tmax;
   for (int k = 0; k < 3; k++) {
      double a = (lo[k] - o[k]) * id[k], b = (hi[k] - o[k]) * id[k];
      if (a > b) { double t = a; a = b; b = t; }
      if (a > t0) t0 = a;
      if (b < t1) t1 = b;
   }
   return t0 <= t1 * (1.0 + 1e-9) + 1e-9;
}

static int boxd(const double *lo, const double *hi, const double *o, const double *id, double tmax)
{
   float l[3] = {(float)lo[0], (float)lo[1], (float)lo[2]}, h[3] = {(float)hi[0], (float)hi[1], (float)hi[2]};
   return box(l, h, o, id, tmax);
}

static void inv_dir(const double *d, double *id)
{
   for (int k = 0; k < 3; k++) id[k] = 1.0 / d[k];
}

/* Moller-Trumbore. det > 0: front face (the geometric normal faces the ray). */
static int tri(const double *o, const double *d, const float *p0, const float *p1, const float *p2, int cull,
               double tmax, double *t, double *u, double *v)
{
   double e1[3], e2[3], pv[3], tv[3], qv[3];
   for (int k = 0; k < 3; k++) {
      e1[k] = (double)p1[k] - p0[k];
      e2[k] = (double)p2[k] - p0[k];
      tv[k] = o[k] - p0[k];
   }
   cross3(pv, d, e2);
   double det = dot3(e1, pv);
   if (det == 0.0 || (cull && det < 0.0)) return 0;
   double inv = 1.0 / det;
   double uu = dot3(tv, pv) * inv;
   if (uu < 0.0 || uu > 1.0) return 0;
   cross3(qv, tv, e1);
   double vv = dot3(d, qv) * inv;
   if (vv < 0.0 || uu + vv > 1.0) return 0;
   double tt = dot3(e2, qv) * inv;
   if (!(tt > 0.0) || !(tt < tmax)) return 0;
   *t = tt;
   *u = uu;
   *v = vv;
   return 1;
}

static void tri_uv(const cmesh *m, uint32_t prim, double u, double v, double *uv)
{
   const uint32_t *i = m->idx + 3 * (size_t)prim;
   const rt_vertex *a = &m->v[i[0]], *b = &m->v[i[1]], *c = &m->v[i[2]];
   double w = 1.0 - u - v;
   uv[0] = a->u * w + b->u * u + c->u * v;
   uv[1] = a->v * w + b->v * u + c->v * v;
}

/* Object-space traversal; h->t is the current closest distance. any: return at the first hit. */
static int trace_mesh(const cmesh *m, uint32_t inst, const double *o, const double *d, int any, int cull, hit_t *h)
{
   double id[3];
   inv_dir(d, id);
   uint32_t st[STACK];
   int sp = 0, found = 0;
   st[sp++] = 0;
   while (sp) {
      const bnode *nd = &m->nodes[st[--sp]];
      if (!box(nd->lo, nd->hi, o, id, h->t)) continue;
      if (nd->n == UINT32_MAX) {
         if (sp + 2 > STACK) return found;   /* cannot happen with median splits */
         st[sp++] = nd->a;
         st[sp++] = nd->a + 1;
         continue;
      }
      for (uint32_t q = nd->a; q < nd->a + nd->n; q++) {
         uint32_t prim = m->order[q];
         const uint32_t *i = m->idx + 3 * (size_t)prim;
         double t, u, v;
         if (!tri(o, d, vpos(m, i[0]), vpos(m, i[1]), vpos(m, i[2]), cull, h->t, &t, &u, &v)) continue;
         if (m->alpha) {
            double uv[2];
            tri_uv(m, prim, u, v, uv);
            if (alpha_hole(uv[0], uv[1])) continue;
         }
         h->t = t;
         h->u = u;
         h->v = v;
         h->inst = inst;
         h->prim = prim;
         found = 1;
         if (any) return 1;
      }
   }
   return found;
}

/* World-space ray against every instance. cull: the primary (raster) visibility. */
static int trace(const rt_check *c, const double *o, const double *d, double tmax, int any, int cull, hit_t *h)
{
   double id[3];
   inv_dir(d, id);
   h->t = tmax;
   int found = 0;
   for (uint32_t i = 0; i < c->ninst; i++) {
      const cinst *in = &c->inst[i];
      if (!boxd(in->lo, in->hi, o, id, h->t)) continue;
      double oo[3], dd[3];
      xpoint(in->inv, o, oo);
      xdir(in->inv, d, dd);
      const cmesh *m = &c->mesh[in->mesh];
      if (trace_mesh(m, i, oo, dd, any, cull && m->cull, h)) {
         found = 1;
         if (any) return 1;
      }
   }
   return found;
}

/* Interpolated world normal at a hit, normalized. */
static void hit_normal(const rt_check *c, const hit_t *h, double *n)
{
   const cinst *in = &c->inst[h->inst];
   const cmesh *m = &c->mesh[in->mesh];
   const uint32_t *i = m->idx + 3 * (size_t)h->prim;
   const rt_vertex *a = &m->v[i[0]], *b = &m->v[i[1]], *cc = &m->v[i[2]];
   double w = 1.0 - h->u - h->v;
   double on[3] = {a->nx * w + b->nx * h->u + cc->nx * h->v, a->ny * w + b->ny * h->u + cc->ny * h->v,
                   a->nz * w + b->nz * h->u + cc->nz * h->v};
   xdir(in->m, on, n);
   norm3(n);
}

static const double var_sign[NVAR][2] = {{0, 0}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}};

/* n += s * (a t1 + b t2) for a tangent basis of n, normalized. */
static void nudge(double *n, double s, double a, double b)
{
   double ref[3] = {0, 1, 0}, t1[3], t2[3];
   if (fabs(n[1]) > 0.9) { ref[0] = 1; ref[1] = 0; }
   cross3(t1, n, ref);
   norm3(t1);
   cross3(t2, n, t1);
   for (int k = 0; k < 3; k++) n[k] += s * (a * t1[k] + b * t2[k]);
   norm3(n);
}

static uint32_t cap8(uint32_t v) { return v > 255 ? 255 : v; }

/* Pixel (px, py) as shaders/rtshade.glsl shades it, variant var (0 = as is). */
static void path(const rt_check *c, uint32_t px, uint32_t py, int var, prec *r)
{
   double sa = var_sign[var][0], sb = var_sign[var][1];
   memset(r, 0, sizeof(*r));
   for (uint32_t k = 0; k < RT_CHECK_RAYS; k++) r->a[k] = r->b[k] = RT_CHECK_POISON;
   r->hdr = RT_CHECK_TAG;
   double u = ((px + 0.5) / c->w) * 2.0 - 1.0, v = 1.0 - ((py + 0.5) / c->h) * 2.0;
   double dir[3];
   for (int k = 0; k < 3; k++) dir[k] = c->fwd[k] + u * c->right[k] + v * c->up[k];
   norm3(dir);
   if (var) {
      for (int k = 0; k < 3; k++) dir[k] += D_PRIMARY * (sa * c->rhat[k] + sb * c->uhat[k]);
      norm3(dir);
   }
   hit_t h, sh;
   if (!trace(c, c->eye, dir, INFINITY, 0, 1, &h)) return;   /* sky: depth 0, no rays */
   const cinst *in = &c->inst[h.inst];
   double P[3], N[3], toc[3];
   madd(P, c->eye, h.t, dir);
   hit_normal(c, &h, N);
   for (int k = 0; k < 3; k++) toc[k] = c->eye[k] - P[k];
   if ((in->flags & RT_FLAG_TWOSIDED) && dot3(N, toc) < 0.0)
      for (int k = 0; k < 3; k++) N[k] = -N[k];
   if (var) nudge(N, D_NORMAL, sa, sb);
   int refl = in->refl > 0.0;
   double origin[3];
   madd(origin, P, c->eps * fmax(1.0, h.t), N);
   uint32_t ns = 0, nr = 0, ns2 = 0;
   int shadow_hit = 0;
   if (c->shadows) {
      ns++;
      shadow_hit = trace(c, origin, c->sun, c->tmax, 1, 0, &sh);
   }
   if (refl) {
      for (uint32_t s = 0; s < c->rpp; s++) {
         uint32_t seed = pcg(px ^ pcg(py ^ pcg(0u * 64u + s)));   /* census: frame 0 */
         double d[3], o[3];
         reflect3(d, dir, N);
         if (in->rough > 0.0) {
            double rd[3];
            rand_dir(&seed, rd);
            for (int k = 0; k < 3; k++) d[k] += in->rough * rd[k];
            norm3(d);
         }
         if (dot3(d, N) <= 0.0) reflect3(d, d, N);
         memcpy(o, origin, sizeof(o));
         for (uint32_t b = 0; b < c->bounces; b++) {
            uint32_t slot = s * c->bounces + b;
            nr++;
            hit_t hh;
            if (!trace(c, o, d, c->tmax, 0, 0, &hh)) {
               if (slot < RT_CHECK_RAYS) r->a[slot] = r->b[slot] = 0;
               break;
            }
            const cinst *hi = &c->inst[hh.inst];
            double hn[3], hp[3], ho[3];
            hit_normal(c, &hh, hn);
            if (dot3(hn, d) > 0.0)
               for (int k = 0; k < 3; k++) hn[k] = -hn[k];
            if (var) nudge(hn, D_HIT, sa, sb);
            madd(hp, o, hh.t, d);
            madd(ho, hp, c->eps * fmax(1.0, hh.t), hn);
            uint32_t aw = hh.inst + 1;
            if (c->shadows) {
               ns2++;
               aw |= 1u << 30 | (trace(c, ho, c->sun, c->tmax, 1, 0, &sh) ? 1u << 31 : 0);
            }
            if (slot < RT_CHECK_RAYS) {
               r->a[slot] = aw;
               r->b[slot] = hh.prim;
            }
            if (hi->refl <= 0.0) break;
            reflect3(d, d, hn);
            memcpy(o, ho, sizeof(o));
         }
      }
   }
   r->hdr |= 1u | (shadow_hit ? 2u : 0u) | (refl ? 4u : 0u);
   r->n[0] = ns;
   r->n[1] = nr;
   r->n[2] = ns2;
   r->cnt = cap8(ns) | cap8(nr) << 8 | cap8(ns2) << 16;
}

/* ---------------- reference ---------------- */

static void deform_water(rt_check *c, const rt_scene *s)
{
   static const uint32_t water_cell[16] = {5, 6, 9, 10, 1, 2, 4, 7, 8, 11, 13, 14, 0, 3, 12, 15};
   const double PI = 3.14159265358979;
   uint32_t g = s->water_grid, g1 = g + 1, vpp = g1 * g1;
   double size = s->water_size, ps = size * 0.25, t = 0.0;   /* the census frame: t = 0 */
   for (uint32_t slot = 0; slot < RT_WATER_PATCHES; slot++) {
      uint32_t cell = water_cell[slot];
      for (uint32_t id = 0; id < vpp; id++) {
         uint32_t i = id % g1, j = id / g1;
         double fu = (double)i / g, fv = (double)j / g;
         double x = -0.5 * size + (cell % 4u) * ps + fu * ps;
         double z = -0.5 * size + (cell / 4u) * ps + fv * ps;
         double h0 = 0.12 * sin(0.31 * x + 0.7) * sin(0.27 * z + 0.3);
         double h0x = 0.12 * 0.31 * cos(0.31 * x + 0.7) * sin(0.27 * z + 0.3);
         double h0z = 0.12 * 0.27 * sin(0.31 * x + 0.7) * cos(0.27 * z + 0.3);
         double hd = 0.35 * sin(0.23 * x + 1.3 * t) + 0.25 * sin(0.19 * z - 1.1 * t + 0.5) +
                     0.12 * sin(0.41 * (x + z) + 2.1 * t);
         double hdx = 0.35 * 0.23 * cos(0.23 * x + 1.3 * t) + 0.12 * 0.41 * cos(0.41 * (x + z) + 2.1 * t);
         double hdz = 0.25 * 0.19 * cos(0.19 * z - 1.1 * t + 0.5) + 0.12 * 0.41 * cos(0.41 * (x + z) + 2.1 * t);
         double w = sin(PI * fu) * sin(PI * fv);
         double wx = PI / ps * cos(PI * fu) * sin(PI * fv);
         double wz = PI / ps * sin(PI * fu) * cos(PI * fv);
         double hh = h0 + w * hd, hx = h0x + w * hdx + wx * hd, hz = h0z + w * hdz + wz * hd;
         double n[3] = {-hx, 1.0, -hz};
         norm3(n);
         rt_vertex *o = &c->verts[s->water_vbase + slot * vpp + id];
         o->px = (float)x; o->py = (float)hh; o->pz = (float)z;
         o->nx = (float)n[0]; o->ny = (float)n[1]; o->nz = (float)n[2];
         o->u = (float)(x * 0.1); o->v = (float)(z * 0.1);
      }
   }
}

static int all_equal(const uint32_t *v, uint32_t mask)
{
   for (int k = 1; k < NVAR; k++)
      if ((v[k] ^ v[0]) & mask) return 0;
   return 1;
}

/* Reference record of sample i and the bits on which all variants agree. */
static void reference(rt_check *c, uint32_t i, sref *R)
{
   prec v[NVAR];
   uint32_t px = (i % c->gx) * c->sx + c->sx / 2, py = (i / c->gx) * c->sy + c->sy / 2;
   for (int k = 0; k < NVAR; k++) path(c, px, py, k, &v[k]);
   R->r = v[0];
   uint32_t w[NVAR];
   for (int k = 0; k < NVAR; k++) w[k] = v[k].hdr;
   R->mhdr = 0xff000000u;
   for (uint32_t bit = 1; bit <= 4; bit <<= 1)
      if (all_equal(w, bit)) R->mhdr |= bit;
   for (int k = 0; k < NVAR; k++) w[k] = v[k].cnt;
   R->mcnt = 0;
   for (int q = 0; q < 3; q++)
      if (all_equal(w, 0xffu << (8 * q))) R->mcnt |= 0xffu << (8 * q);
   memset(R->ma, 0, sizeof(R->ma));
   memset(R->mb, 0, sizeof(R->mb));
   int any_diverged = 0;
   for (uint32_t s = 0; s < c->rpp; s++) {
      int diverged = 0;
      for (uint32_t b = 0; b < c->bounces; b++) {
         uint32_t slot = s * c->bounces + b;
         if (slot >= RT_CHECK_RAYS) break;
         if (diverged) continue;
         uint32_t wa[NVAR], wb[NVAR];
         for (int k = 0; k < NVAR; k++) {
            wa[k] = v[k].a[slot];
            wb[k] = v[k].b[slot];
         }
         if (!all_equal(wa, INST_BITS)) {
            diverged = any_diverged = 1;   /* this and later bounces of the ray follow different paths */
            continue;
         }
         R->ma[slot] = INST_BITS | (all_equal(wa, SHADOW_BITS) ? SHADOW_BITS : 0);
         R->mb[slot] = all_equal(wb, ~0u) ? ~0u : 0;
      }
   }
   /* the reflection and secondary shadow counts follow the paths: compared only when no path diverged */
   if (any_diverged) R->mcnt &= 0xffu;
}

/* The executor's scene and the reference must have the same structure: the same triangles (scene.c drops
 * degenerate ones by a float test) in the same order, so that primitive ids agree, and the same materials
 * as far as the shaders branch on them (reflective or not, roughness, pattern). */
static int same_structure(const rt_scene *a, const rt_scene *b)
{
   if (a->nverts != b->nverts || a->nindices != b->nindices || a->nmeshes != b->nmeshes || a->ninst != b->ninst ||
       a->water_grid != b->water_grid || a->water_vbase != b->water_vbase)
      return 0;
   if (memcmp(a->indices, b->indices, sizeof(uint32_t) * (size_t)a->nindices)) return 0;
   for (uint32_t m = 0; m < a->nmeshes; m++)
      if (a->meshes[m].first_index != b->meshes[m].first_index || a->meshes[m].base_vertex != b->meshes[m].base_vertex ||
          a->meshes[m].index_count != b->meshes[m].index_count)
         return 0;
   for (uint32_t i = 0; i < a->ninst; i++)
      if (a->inst[i].mesh != b->inst[i].mesh || a->info[i].flags != b->info[i].flags ||
          (a->info[i].params[0] > 0) != (b->info[i].params[0] > 0) || a->info[i].params[1] != b->info[i].params[1] ||
          a->info[i].params[2] != b->info[i].params[2])
         return 0;
   return 1;
}

rt_check *rt_check_create(const rt_scene *exe, const rt_params *p)
{
   rt_check *c = calloc(1, sizeof(*c));
   if (!c) return NULL;
   rt_scene_ref_build(&c->ref, p);
   const rt_scene *s = &c->ref;
   if (!same_structure(&c->ref, exe)) {
      /* still a sound check, but the CRC may then differ between platforms */
      fprintf(stderr, "check: the reference scene's structure differs from the executor's; using the executor's\n");
      rt_scene_ref_free(&c->ref);
      c->exe_geometry = 1;
      s = exe;
   }
   c->w = p->width;
   c->h = p->height;
   rt_check_grid(c->w, c->h, &c->sx, &c->sy, &c->gx, &c->gy);
   c->n = c->gx * c->gy;
   c->verts = malloc(sizeof(rt_vertex) * (size_t)s->nverts);
   c->mesh = calloc(s->nmeshes, sizeof(cmesh));
   c->inst = calloc(s->ninst, sizeof(cinst));
   c->refs = calloc(c->n ? c->n : 1, sizeof(sref));
   if (!c->verts || !c->mesh || !c->inst || !c->refs) goto fail;
   memcpy(c->verts, s->verts, sizeof(rt_vertex) * (size_t)s->nverts);
   deform_water(c, s);
   c->nmesh = s->nmeshes;
   for (uint32_t m = 0; m < s->nmeshes; m++) {
      const rt_mesh *me = &s->meshes[m];
      cmesh *cm = &c->mesh[m];
      cm->v = c->verts + me->base_vertex;
      cm->idx = s->indices + me->first_index;
      cm->ntris = me->index_count / 3;
      cm->alpha = (int)me->alpha;
      cm->cull = !me->twosided;
      if (mesh_build(cm)) goto fail;
   }
   c->ninst = s->ninst;
   for (uint32_t i = 0; i < s->ninst; i++) {
      cinst *in = &c->inst[i];
      rt_xform xf;
      rt_scene_ref_xform(s, i, rt_frame_time(0), &xf);
      for (int k = 0; k < 12; k++) in->m[k] = xf.r[k];
      inv34(in->m, in->inv);
      in->mesh = s->inst[i].mesh;
      in->flags = s->info[i].flags;
      in->refl = s->info[i].params[0];
      in->rough = floor((double)s->info[i].params[1] * 255.0 + 0.5) / 255.0;
      const bnode *root = &c->mesh[in->mesh].nodes[0];
      for (int k = 0; k < 3; k++) {
         in->lo[k] = INFINITY;
         in->hi[k] = -INFINITY;
      }
      for (int corner = 0; corner < 8; corner++) {
         double p[3] = {corner & 1 ? root->hi[0] : root->lo[0], corner & 2 ? root->hi[1] : root->lo[1],
                        corner & 4 ? root->hi[2] : root->lo[2]}, q[3];
         xpoint(in->m, p, q);
         for (int k = 0; k < 3; k++) {
            if (q[k] < in->lo[k]) in->lo[k] = q[k];
            if (q[k] > in->hi[k]) in->hi[k] = q[k];
         }
      }
      for (int k = 0; k < 3; k++) {
         double pad = 1e-5 * (1.0 + fabs(in->lo[k]) + fabs(in->hi[k]));
         in->lo[k] -= pad;
         in->hi[k] += pad;
      }
   }
   float eye[3], fwd[3], right[3], up[3];
   rt_scene_ref_camera(s, 0, (float)c->w / (float)c->h, eye, fwd, right, up);
   rt_frame_ubo u;
   rt_scene_ref_frame_ubo(s, p, 0, 0, 1, &u);
   for (int k = 0; k < 3; k++) {
      c->eye[k] = eye[k];
      c->fwd[k] = fwd[k];
      c->right[k] = c->rhat[k] = right[k];
      c->up[k] = c->uhat[k] = up[k];
      c->sun[k] = u.sun_dir[k];
   }
   norm3(c->rhat);
   norm3(c->uhat);
   c->tmax = u.params[0];
   c->eps = u.params[1];
   c->shadows = (u.ip[3] & RT_UBO_SHADOWS) != 0;
   c->rpp = u.ip2[0];
   c->bounces = u.ip2[1];

   uint64_t sum[3] = {0, 0, 0}, refl = 0;
   c->crc = 0;
   for (uint32_t i = 0; i < c->n; i++) {
      sref *R = &c->refs[i];
      reference(c, i, R);
      for (int k = 0; k < 3; k++) sum[k] += R->r.n[k];
      refl += (R->r.hdr & 5u) == 5u;
      /* the CRC: coverage, shadow and reflective bits, counts and hit instances with their masks; not the
       * primitive ids, whose comparability is the part most sensitive to last-bit differences in the
       * geometry the two executors' compilers generate */
      uint32_t words[5 + 2 * RT_CHECK_RAYS];
      uint32_t nw = 0;
      words[nw++] = i;
      words[nw++] = R->r.hdr & R->mhdr;
      words[nw++] = R->mhdr;
      words[nw++] = R->r.cnt & R->mcnt;
      words[nw++] = R->mcnt;
      for (uint32_t k = 0; k < RT_CHECK_RAYS; k++) {
         words[nw++] = R->r.a[k] & R->ma[k];
         words[nw++] = R->ma[k];
      }
      c->crc = rt_crc32(c->crc, words, nw * sizeof(uint32_t));
   }
   double scale = c->n ? (double)c->w * c->h / c->n : 0;
   for (int k = 0; k < 3; k++) c->est[k] = sum[k] * scale;
   c->refl_est = c->n ? (double)refl / c->n : 0;
   return c;
fail:
   rt_check_free(c);
   return NULL;
}

void rt_check_free(rt_check *c)
{
   if (!c) return;
   for (uint32_t m = 0; c->mesh && m < c->nmesh; m++) {
      free(c->mesh[m].nodes);
      free(c->mesh[m].order);
   }
   free(c->mesh);
   free(c->inst);
   free(c->verts);
   free(c->refs);
   if (!c->exe_geometry) rt_scene_ref_free(&c->ref);
   free(c);
}

static void dump(const rt_check *c, uint32_t i, const uint32_t *g)
{
   const sref *R = &c->refs[i];
   fprintf(stderr, "check: sample %u (pixel %u,%u): gpu hdr %08x cnt %08x, cpu hdr %08x/%08x cnt %08x/%08x\n", i,
           (i % c->gx) * c->sx + c->sx / 2, (i / c->gx) * c->sy + c->sy / 2, g[0], g[1], R->r.hdr, R->mhdr, R->r.cnt,
           R->mcnt);
   for (uint32_t k = 0; k < RT_CHECK_RAYS; k++)
      if (R->ma[k] || g[2 + 2 * k] != RT_CHECK_POISON || R->r.a[k] != RT_CHECK_POISON)
         fprintf(stderr, "check:   ray %u: gpu %08x %u, cpu %08x %u (mask %08x %08x)\n", k, g[2 + 2 * k], g[3 + 2 * k],
                 R->r.a[k], R->r.b[k], R->ma[k], R->mb[k]);
}

void rt_check_compare(const rt_check *c, const uint32_t *records, const uint32_t counters[3], const uint8_t *rgba,
                      rt_check_result *r)
{
   memset(r, 0, sizeof(*r));
   r->first_bad = -1;
   r->samples = c->n;
   r->crc = c->crc;
   r->exe_geometry = c->exe_geometry;
   uint32_t shown = 0;
   for (uint32_t i = 0; i < c->n; i++) {
      const sref *R = &c->refs[i];
      const uint32_t *g = records + (size_t)i * RT_CHECK_REC;
      uint32_t px = (i % c->gx) * c->sx + c->sx / 2, py = (i / c->gx) * c->sy + c->sy / 2;
      if ((g[0] & 0xff000000u) != RT_CHECK_TAG) {
         r->unwritten++;
         if (r->first_bad < 0) r->first_bad = (int)i;
         continue;
      }
      if (!(R->mhdr & 1u)) continue;   /* coverage itself differs between the variants */
      r->compared++;
      int bad = ((g[0] ^ R->r.hdr) & R->mhdr) || ((g[1] ^ R->r.cnt) & R->mcnt);
      for (uint32_t k = 0; k < RT_CHECK_RAYS; k++) {
         if (!R->ma[k]) continue;
         uint32_t ga = g[2 + 2 * k], a = R->r.a[k] & INST_BITS;
         int bad_ray = ((ga ^ R->r.a[k]) & R->ma[k]) || ((g[3 + 2 * k] ^ R->r.b[k]) & R->mb[k]);
         bad |= bad_ray;
         if (R->r.a[k] == RT_CHECK_POISON && ga == RT_CHECK_POISON) continue;   /* no ray here on either side */
         r->rays_compared++;
         r->rays_mismatched += bad_ray;
         if (a && a != INST_BITS) {   /* the reference ray hits an instance */
            r->hits_compared++;
            r->hits_mismatched += bad_ray;
            r->prims_compared += R->mb[k] != 0;
         }
      }
      /* the composite's reflective flag (alpha) of a covered pixel, or 0 for the sky */
      if (!(R->r.hdr & 1u) || (R->mhdr & 4u)) {
         int want = (R->r.hdr & 5u) == 5u;
         bad |= (rgba[((size_t)py * c->w + px) * 4 + 3] >= 128) != want;
      }
      if (bad) {
         r->mismatched++;
         if (r->first_bad < 0) r->first_bad = (int)i;
         if (shown++ < 3) dump(c, i, g);
      }
   }
   for (int k = 0; k < 3; k++) {
      r->rays[k] = counters[k];
      r->rays_expected[k] = c->est[k];
   }
   r->rays_ok = 1;
   for (int k = 0; k < 3; k++)
      if (fabs((double)r->rays[k] - c->est[k]) > RAY_TOL * c->est[k] + RAY_ABS * c->w * c->h) r->rays_ok = 0;
   r->refl_frac = rt_alpha_fraction(rgba, c->w, c->h, c->w * 4);
   r->refl_frac_expected = c->refl_est;
   r->refl_ok = fabs(r->refl_frac - c->refl_est) <= REFL_TOL;
   r->valid = r->unwritten == 0 && r->compared * 2 >= r->samples && r->mismatched <= 1 + MAX_MISMATCH * r->compared &&
              r->rays_mismatched <= 1 + MAX_MISMATCH * r->rays_compared &&
              r->hits_mismatched <= 1 + MAX_MISMATCH * r->hits_compared && r->rays_ok && r->refl_ok;
}

void rt_check_json(rt_json *j, const rt_check_result *r)
{
   char crc[16];
   snprintf(crc, sizeof(crc), "%08x", r->crc);
   rt_json_obj(j, "check");
   rt_json_bool(j, "valid", r->valid);
   rt_json_str(j, "crc", crc);
   rt_json_str(j, "reference", r->exe_geometry ? "cpu-sample-executor-geometry" : "cpu-sample");
   rt_json_int(j, "samples", r->samples);
   rt_json_int(j, "compared", r->compared);
   rt_json_int(j, "mismatched", r->mismatched);
   rt_json_int(j, "unwritten", r->unwritten);
   rt_json_int(j, "rays_compared", r->rays_compared);
   rt_json_int(j, "rays_mismatched", r->rays_mismatched);
   rt_json_int(j, "hits_compared", r->hits_compared);
   rt_json_int(j, "hits_mismatched", r->hits_mismatched);
   rt_json_int(j, "prims_compared", r->prims_compared);
   rt_json_obj(j, "rays_expected");
   rt_json_int(j, "primary_shadow", (int64_t)llround(r->rays_expected[0]));
   rt_json_int(j, "reflection", (int64_t)llround(r->rays_expected[1]));
   rt_json_int(j, "secondary_shadow", (int64_t)llround(r->rays_expected[2]));
   rt_json_end(j);
   rt_json_bool(j, "rays_ok", r->rays_ok);
   rt_json_num(j, "reflective_pixel_frac_expected", r->refl_frac_expected);
   rt_json_bool(j, "reflective_ok", r->refl_ok);
   rt_json_end(j);
}
