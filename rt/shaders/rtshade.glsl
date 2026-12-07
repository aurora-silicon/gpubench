// SPDX-License-Identifier: GPL-2.0-only
// Per-pixel reflection + shadow shading shared by rtreflect.comp (ray queries) and rtpipe.rgen
// (ray-tracing pipeline). The includer defines the resources (rtres.glsl), trace_closest() and
// trace_shadow() before including this file. MSL twin: shade_pixel in rt.metal.

// Output check (common/rtcheck.h): only the census frame's pipeline is created with CHECK = true; the
// timed frames' pipeline compiles without the check code.
layout(constant_id = 0) const bool CHECK = false;
#define CHECK_RAYS 16u
#define CHECK_REC (2u + 2u * CHECK_RAYS)
#define CHECK_TAG 0x5c000000u

// First word of px's check record, or ~0u when px is not a check sample.
uint check_record(uvec2 px)
{
   uint g = fr.ip2.w;
   uint sx = g & 255u, sy = (g >> 8) & 255u, gx = (g >> 16) & 255u, gy = g >> 24;
   if (!CHECK || sx == 0u || sy == 0u || px.x % sx != sx / 2u || px.y % sy != sy / 2u) return ~0u;
   uint ix = px.x / sx, iy = px.y / sy;
   if (ix >= gx || iy >= gy) return ~0u;
   return (iy * gx + ix) * CHECK_REC;
}

void shade_pixel(uvec2 px)
{
   uint W = fr.ip.x, H = fr.ip.y;
   if (px.x >= W || px.y >= H) return;
   uint rec = check_record(px);
   float depth = texelFetch(g_depth, ivec2(px), 0).r;
   if (depth == 0.0) {
      imageStore(o_rt, ivec2(px), vec4(0.0, 0.0, 0.0, 1.0));
      if (rec != ~0u) {
         check[rec] = CHECK_TAG;
         check[rec + 1u] = 0u;
      }
      return;
   }
   vec4 nr = texelFetch(g_normal, ivec2(px), 0);
   float rough = texelFetch(g_albedo, ivec2(px), 0).w;
   vec2 ndc = (vec2(px) + 0.5) / vec2(float(W), float(H)) * 2.0 - 1.0;
   vec4 wp = fr.inv_view_proj * vec4(ndc, depth, 1.0);
   vec3 P = wp.xyz / wp.w;
   vec3 N = normalize(nr.xyz);
   float refl = nr.w;
   vec3 cam = fr.cam_pos.xyz;
   vec3 V = normalize(P - cam);
   vec3 sun = fr.sun_dir.xyz;
   float tmax = fr.params.x;
   float eps = fr.params.y * max(1.0, length(P - cam));
   vec3 origin = P + N * eps;
   uint flags = fr.ip.w;
   uint n_shadow = 0u, n_refl = 0u, n_shadow2 = 0u;

   float shadow = 1.0;
   if ((flags & UBO_SHADOWS) != 0u) {
      n_shadow++;
      shadow = trace_shadow(origin, sun, tmax) ? 0.0 : 1.0;
   }

   vec3 acc = vec3(0.0);
   if (refl > 0.0) {
      uint rpp = fr.ip2.x, bounces = fr.ip2.y;
      for (uint s = 0u; s < rpp; s++) {
         uint seed = pcg(px.x ^ pcg(px.y ^ pcg(fr.ip.z * 64u + s)));
         vec3 d = reflect(V, N);
         if (rough > 0.0) d = normalize(d + rough * rand_dir(seed));
         if (dot(d, N) <= 0.0) d = reflect(d, N);
         vec3 o = origin;
         vec3 thr = vec3(1.0);
         for (uint b = 0u; b < bounces; b++) {
            n_refl++;
            uint slot = rec != ~0u && s * bounces + b < CHECK_RAYS ? rec + 2u + 2u * (s * bounces + b) : ~0u;
            float t;
            uint inst, prim;
            vec2 bary;
            if (!trace_closest(o, d, tmax, t, inst, prim, bary)) {
               if (slot != ~0u) {
                  check[slot] = 0u;
                  check[slot + 1u] = 0u;
               }
               acc += thr * sky(d, sun);
               break;
            }
            InstInfo ii = info[inst];
            Xform x = xf[inst];
            uint base = ii.first_index + prim * 3u;
            Vertex v0 = verts[indices[base] + ii.base_vertex];
            Vertex v1 = verts[indices[base + 1u] + ii.base_vertex];
            Vertex v2 = verts[indices[base + 2u] + ii.base_vertex];
            float w = 1.0 - bary.x - bary.y;
            vec3 on = vec3(v0.nx, v0.ny, v0.nz) * w + vec3(v1.nx, v1.ny, v1.nz) * bary.x +
                      vec3(v2.nx, v2.ny, v2.nz) * bary.y;
            vec2 uv = vec2(v0.u, v0.v) * w + vec2(v1.u, v1.v) * bary.x + vec2(v2.u, v2.v) * bary.y;
            vec3 hn = normalize(xform_dir(x, on));
            if (dot(hn, d) > 0.0) hn = -hn;
            vec3 hp = o + d * t;
            vec3 alb = surface_albedo(ii, uv);
            float hrefl = ii.params.x;
            vec3 ho = hp + hn * (fr.params.y * max(1.0, t));
            float sh = 1.0;
            if ((flags & UBO_SHADOWS) != 0u) {
               n_shadow2++;
               sh = trace_shadow(ho, sun, tmax) ? 0.0 : 1.0;
            }
            if (slot != ~0u) {
               check[slot] = (inst + 1u) | ((flags & UBO_SHADOWS) != 0u ? (1u << 30) | (sh == 0.0 ? 1u << 31 : 0u) : 0u);
               check[slot + 1u] = prim;
            }
            vec3 direct = alb * (fr.params.z + fr.sun_dir.w * max(dot(hn, sun), 0.0) * sh);
            acc += thr * direct * (1.0 - hrefl);
            if (hrefl <= 0.0) break;
            thr *= hrefl;
            d = reflect(d, hn);
            o = ho;
            if (b + 1u == bounces) acc += thr * sky(d, sun);
         }
      }
      acc /= float(rpp);
   }
   imageStore(o_rt, ivec2(px), vec4(acc, shadow));
   if (rec != ~0u) {
      check[rec] = CHECK_TAG | 1u | (shadow == 0.0 ? 2u : 0u) | (refl > 0.0 ? 4u : 0u);
      check[rec + 1u] = min(n_shadow, 255u) | (min(n_refl, 255u) << 8) | (min(n_shadow2, 255u) << 16);
   }
   if ((flags & UBO_COUNT) != 0u) {
      atomicAdd(counters[0], n_shadow);
      atomicAdd(counters[1], n_refl);
      atomicAdd(counters[2], n_shadow2);
   }
}
