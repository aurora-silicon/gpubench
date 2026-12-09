// SPDX-License-Identifier: GPL-2.0-only
// Cyberpunk 2077 representative Metal shaders: exact algorithmic twins of
// cp_fog.comp, cp_light_classify.comp, cp_light.comp, cp_gbuf.{vert,frag},
// cp_depth.vert, and cp_disjoint_cdm.{comp,frag}.
#include <metal_stdlib>
using namespace metal;

/* ==================== 1. compute.volumetric_fog ==================== */

struct CpFogLight {
   float4 pos_rad;
   float4 col_int;
   float2 sh_scale;
   float sh_off_x;
   float sh_off_y;
   uint flags;
   uint mask;
   float falloff;
   float bias;
};

struct CpFogPC {
   uint wx;
   uint wy;
   uint wz;
   uint nlights;
};

kernel void cp_fog_main(constant float4 *ubo [[buffer(0)]],
                        device const CpFogLight *lights_buf [[buffer(1)]],
                        constant CpFogPC &pc [[buffer(2)]],
                        texture3d<float, access::sample> noise_tex [[texture(0)]],
                        texture2d<float, access::sample> shadow_tex [[texture(1)]],
                        texture2d<float, access::sample> lut_tex [[texture(2)]],
                        texture3d<half, access::write> dst_vol [[texture(3)]],
                        sampler smp_rep [[sampler(0)]],
                        sampler smp_clamp [[sampler(1)]],
                        uint3 gid [[thread_position_in_grid]])
{
   if (gid.x >= pc.wx || gid.y >= pc.wy || gid.z >= pc.wz)
      return;

   float4 pre = float4(0.0f);
   for (uint p = 0u; p < 16u; p++) {
      pre = fma(ubo[p], ubo[p + 16u], pre + ubo[p + 32u] * 0.0625f);
   }
   float pre_gain = clamp(0.75f + (pre.x + pre.y + pre.z + pre.w) * 0.0625f, 0.5f, 1.5f);
   float slice_scale = ubo[48u + (gid.z & 15u)].x;

   float3 fpos = float3((float(gid.x) + 0.5f) / float(pc.wx),
                        (float(gid.y) + 0.5f) / float(pc.wy),
                        (float(gid.z) + 0.5f) / float(pc.wz));

   float3 base_nuv = float3((float(gid.x & 31u) + 0.5f) * (1.0f / 32.0f),
                            (float(gid.y & 31u) + 0.5f) * (1.0f / 32.0f),
                            (float(gid.z & 15u) + 0.5f) * (1.0f / 16.0f));
   float2 base_dens = noise_tex.sample(smp_rep, base_nuv, level(0.0f)).rg;

   float2 lut_uv = float2((float((gid.x + gid.z) & 63u) + 0.5f) * (1.0f / 64.0f),
                          (float((gid.y + gid.z) & 63u) + 0.5f) * (1.0f / 64.0f));
   float3 lut_tint = lut_tex.sample(smp_clamp, lut_uv, level(0.0f)).rgb;

   float3 scatter = float3(0.03125f) * base_dens.x;
   float ext = 0.0625f * base_dens.y * slice_scale;

   for (uint i = 0u; i < pc.nlights; i++) {
      CpFogLight L = lights_buf[i];
      uint ltype = (L.flags & 0xff000000u) >> 24u;
      uint layer = (L.mask & 0x00ff0000u) >> 16u;

      float3 d = fpos - L.pos_rad.xyz;
      float dist2 = dot(d, d);
      float atten = max(0.0f, 1.0f - dist2 * L.pos_rad.w);

      uint sx0 = (gid.x + layer * 3u + i * 7u) & 127u;
      uint sy0 = (gid.y + ltype * 5u + gid.z) & 127u;
      uint sx1 = (sx0 + 13u) & 127u;
      uint sy1 = (sy0 + 29u) & 127u;
      float2 suv0 = float2((float(sx0) + 0.5f) * (1.0f / 128.0f), (float(sy0) + 0.5f) * (1.0f / 128.0f));
      float2 suv1 = float2((float(sx1) + 0.5f) * (1.0f / 128.0f), (float(sy1) + 0.5f) * (1.0f / 128.0f));

      float s0 = shadow_tex.sample(smp_clamp, suv0, level(0.0f)).x;
      float s1 = shadow_tex.sample(smp_clamp, suv1, level(0.0f)).x;

      uint nx = (gid.x + i * 5u) & 31u;
      uint ny = (gid.y + i * 3u) & 31u;
      uint nz = (gid.z + i) & 15u;
      float3 nuv = float3((float(nx) + 0.5f) * (1.0f / 32.0f),
                          (float(ny) + 0.5f) * (1.0f / 32.0f),
                          (float(nz) + 0.5f) * (1.0f / 16.0f));
      float2 n2 = noise_tex.sample(smp_rep, nuv, level(0.0f)).rg;

      float vis0 = (s0 > L.bias) ? 1.0f : 0.25f;
      float vis1 = (s1 > L.bias) ? 1.0f : 0.25f;
      float sh = fma(abs(d.x - d.y), 0.25f, 0.5f) * (vis0 + vis1) * 0.5f;
      float spot = (ltype != 0u) ? clamp(L.sh_scale.x * L.sh_off_x + L.sh_scale.y * L.sh_off_y, 0.25f, 1.0f)
                                 : 1.0f;

      scatter += L.col_int.rgb * (L.col_int.w * atten * sh * spot * (0.5f + 0.5f * n2.x));
      ext += L.falloff * atten * (0.25f + 0.5f * n2.y);
   }

   float3 out_rgb = clamp(scatter * lut_tint * pre_gain, float3(0.0f), float3(4.0f));
   float out_a = clamp(ext * pre_gain, 0.0f, 4.0f);
   dst_vol.write(half4(half3(out_rgb), half(out_a)), gid);
}

/* ==================== 2. compute.tiled_lighting ==================== */

struct CpLightClassifyPC {
   uint tx;
   uint ty;
   uint nlights;
   uint seed;
};

kernel void cp_light_classify_main(device const float4 *lights_buf [[buffer(0)]],
                                   device uint *tile_masks [[buffer(1)]],
                                   constant CpLightClassifyPC &pc [[buffer(2)]],
                                   uint tid [[thread_position_in_grid]])
{
   uint total = pc.tx * pc.ty;
   if (tid >= total)
      return;
   uint ix = tid % pc.tx;
   uint iy = tid / pc.tx;
   float2 tcenter = float2((float(ix) + 0.5f) / float(pc.tx), (float(iy) + 0.5f) / float(pc.ty));
   uint m = 0u;
   for (uint i = 0u; i < pc.nlights; i++) {
      float4 lp = lights_buf[i * 2u];
      float2 d = tcenter - lp.xy;
      if (dot(d, d) < lp.w)
         m |= (1u << i);
   }
   m |= (1u << ((ix + iy + pc.seed) & 7u));
   m |= (1u << ((ix * 3u + iy * 5u + pc.seed + 8u) & 15u));
   tile_masks[tid] = (m & 0x00ffffffu) | (((pc.seed ^ ix ^ iy) & 0xffu) << 24u);
}

struct CpLightPC {
   uint w;
   uint h;
   uint steps;
   uint seed;
};

kernel void cp_light_main(texture2d<float, access::sample> depth_tex [[texture(0)]],
                          texture2d<float, access::sample> gbuf_norm [[texture(1)]],
                          texture2d<float, access::sample> gbuf_albedo [[texture(2)]],
                          texture2d<half, access::write> dst_hdr [[texture(3)]],
                          sampler smp [[sampler(0)]],
                          device const uint *tile_masks [[buffer(0)]],
                          device const float4 *lights_buf [[buffer(1)]],
                          constant CpLightPC &pc [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]])
{
   if (gid.x >= pc.w || gid.y >= pc.h)
      return;

   uint tx = (pc.w + 7u) >> 3u;
   uint tile_id = (gid.y >> 3u) * tx + (gid.x >> 3u);
   uint packed_mask = tile_masks[tile_id];
   uint tag = (packed_mask & 0xff000000u) >> 24u;
   uint lmask = packed_mask & 0x0000ffffu;

   float2 g_uv = float2((float(gid.x & 255u) + 0.5f) * (1.0f / 256.0f),
                        (float(gid.y & 255u) + 0.5f) * (1.0f / 256.0f));
   float4 gn = gbuf_norm.sample(smp, g_uv, level(0.0f));
   float3 alb = gbuf_albedo.sample(smp, g_uv, level(0.0f)).rgb;
   float center_d = depth_tex.sample(smp, g_uv, level(0.0f)).x;

   float3 N = normalize(gn.rgb * 2.0f - float3(1.0f));
   float rough = clamp(gn.a, 0.0625f, 1.0f);
   float2 pix_uv = float2((float(gid.x) + 0.5f) / float(pc.w), (float(gid.y) + 0.5f) / float(pc.h));

   float2 r0 = float2(float(gid.x & 255u), float(gid.y & 255u));
   float2 r1 = r0 + float2(3.0f, 1.0f);
   float2 r2 = r0 + float2(1.0f, 5.0f);
   float2 dir0 = float2(1.0f + N.x * 2.0f, 1.0f - N.y * 2.0f);
   float2 dir1 = float2(-1.0f + N.y * 2.0f, 2.0f + N.x);
   float2 dir2 = float2(2.0f - N.x, -1.0f + N.z * 2.0f);
   float hit0 = 0.0f;
   float hit1 = 0.0f;
   float hit2 = 0.0f;
   float occ = 0.0f;
   float refl = 0.0f;

   for (uint s = 0u; s < pc.steps; s++) {
      r0 += dir0;
      r1 += dir1;
      r2 += dir2;
      float2 r3 = r0 + r1 * 0.5f;

      uint x0 = uint(int(floor(r0.x)) & 255);
      uint y0 = uint(int(floor(r0.y)) & 255);
      uint x1 = uint(int(floor(r1.x)) & 255);
      uint y1 = uint(int(floor(r1.y)) & 255);
      uint x2 = uint(int(floor(r2.x)) & 255);
      uint y2 = uint(int(floor(r2.y)) & 255);
      uint x3 = uint(int(floor(r3.x)) & 255);
      uint y3 = uint(int(floor(r3.y)) & 255);

      float d0 = depth_tex.sample(smp, float2((float(x0) + 0.5f) * (1.0f / 256.0f), (float(y0) + 0.5f) * (1.0f / 256.0f)), level(0.0f)).x;
      float d1 = depth_tex.sample(smp, float2((float(x1) + 0.5f) * (1.0f / 256.0f), (float(y1) + 0.5f) * (1.0f / 256.0f)), level(0.0f)).x;
      float d2 = depth_tex.sample(smp, float2((float(x2) + 0.5f) * (1.0f / 256.0f), (float(y2) + 0.5f) * (1.0f / 256.0f)), level(0.0f)).x;
      float d3 = depth_tex.sample(smp, float2((float(x3) + 0.5f) * (1.0f / 256.0f), (float(y3) + 0.5f) * (1.0f / 256.0f)), level(0.0f)).x;

      float thresh = center_d + float(s + 1u) * 0.015625f;
      hit0 += (d0 < thresh) ? 0.0625f : 0.0f;
      hit1 += (d1 < thresh) ? 0.0625f : 0.0f;
      hit2 += (d2 < thresh) ? 0.0625f : 0.0f;
      occ += fma(abs(d3 - center_d), 0.25f, 0.03125f);
      refl += (d0 + d1 + d2 - 3.0f * d3) * 0.0625f;
   }

   float inv_steps = 1.0f / float(pc.steps);
   float ao = clamp(1.0f - (hit0 + hit1 + hit2) * inv_steps, 0.125f, 1.0f);

   float3 lit = alb * (0.125f * ao);
   uint bits = lmask;
   while (bits != 0u) {
      uint li = ctz(bits);
      bits &= (bits - 1u);
      float4 lp = lights_buf[li * 2u];
      float4 lc = lights_buf[li * 2u + 1u];
      float3 lv = float3(lp.xy - pix_uv, lp.z - center_d);
      float d2 = dot(lv, lv) + 0.0625f;
      float ndl = max(0.0f, dot(N, lv * rsqrt(d2)));
      float spec = fma(abs(ndl - rough), 0.5f, 0.25f);
      lit += alb * lc.rgb * (lc.w * ndl * spec / d2);
   }

   float tag_bias = float(tag) * (1.0f / 512.0f);
   float3 out_rgb = clamp(lit * (1.0f + clamp(refl * inv_steps, -0.25f, 0.25f)) + float3(tag_bias),
                          float3(0.0f), float3(4.0f));
   float out_a = clamp(occ * inv_steps, 0.0f, 4.0f);
   dst_hdr.write(half4(half3(out_rgb), half(out_a)), gid);
}

/* ==================== 3. render.gbuf_opaque ==================== */

struct CpGbufPC {
   uint draw_id;
   uint mat_flags;
   uint seed;
   uint pad;
};

struct CpGbufVOut {
   float4 pos [[position]];
   float2 uv;
   uint draw_id [[flat]];
};

struct CpGbufFOut {
   float4 rt0 [[color(0)]];
   float4 rt1 [[color(1)]];
   float4 rt2 [[color(2)]];
   half2 rt3 [[color(3)]];
};

static constant float2 kCpQuad6[6] = {
   float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f),
   float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
};

vertex CpGbufVOut cp_gbuf_vs(uint vid [[vertex_id]], constant CpGbufPC &pc [[buffer(0)]])
{
   uint cell = pc.draw_id % 160u;
   uint cx = cell & 15u;
   uint cy = cell >> 4u;
   float2 c = kCpQuad6[vid % 6u];
   float x0 = float(cx) * (1.0f / 16.0f);
   float y0 = float(cy) * (1.0f / 10.0f);
   float x1 = min(1.0f, float(cx + 2u) * (1.0f / 16.0f));
   float y1 = min(1.0f, float(cy + 2u) * (1.0f / 10.0f));
   float2 uv = float2(mix(x0, x1, c.x), mix(y0, y1, c.y));
   float z = clamp(0.95f - float(pc.draw_id) * 0.0005f, 0.05f, 0.95f);
   CpGbufVOut o;
   o.pos = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, z, 1.0f);
   o.uv = uv;
   o.draw_id = pc.draw_id;
   return o;
}

fragment CpGbufFOut cp_gbuf_fs(CpGbufVOut in [[stage_in]],
                               texture2d<float, access::sample> norm_tex [[texture(0)]],
                               texture2d<float, access::sample> rough_tex [[texture(1)]],
                               texture2d<float, access::sample> albedo_tex [[texture(2)]],
                               sampler smp [[sampler(0)]],
                               constant CpGbufPC &pc [[buffer(0)]])
{
   uint2 px = uint2(in.pos.xy);
   uint tx = (px.x + in.draw_id * 3u) & 63u;
   uint ty = (px.y + in.draw_id * 5u) & 63u;
   float2 tuv = float2((float(tx) + 0.5f) * (1.0f / 64.0f), (float(ty) + 0.5f) * (1.0f / 64.0f));
   float2 ddx = float2(1.0f / 64.0f, 0.0f);
   float2 ddy = float2(0.0f, 1.0f / 64.0f);

   float2 nm = norm_tex.sample(smp, tuv, gradient2d(ddx, ddy)).rg;
   float rough = rough_tex.sample(smp, tuv, gradient2d(ddx, ddy)).r;
   float3 alb = albedo_tex.sample(smp, tuv, gradient2d(ddx, ddy)).rgb;

   float3 tint = float3(0.0f);
   if ((pc.mat_flags & 1u) != 0u) {
      float shared_mod = fma(abs(nm.x - 0.5f), 1.5f, 0.25f) * (rough + 0.125f);
      tint = alb * (shared_mod * 0.5f) + float3(nm.y * 0.125f);
   }
   float post_mod = fma(abs(nm.x - 0.5f), 1.5f, 0.25f) * (rough + 0.125f);

   float nz = sqrt(max(0.0625f, 1.0f - (nm.x * nm.x + nm.y * nm.y) * 0.25f));
   float seed_bias = float(pc.seed & 15u) * (1.0f / 64.0f);
   float3 out_alb = clamp(alb * 0.5f + tint * 0.5f + float3(seed_bias, post_mod * 0.25f, 0.0f),
                          float3(0.0f), float3(1.0f));
   float metallic = clamp(rough * 0.5f + nm.y * 0.25f, 0.0f, 1.0f);
   float em = clamp(post_mod * 0.75f + seed_bias, 0.0f, 2.0f);

   CpGbufFOut o;
   o.rt0 = float4(nm.x, nm.y, nz, 1.0f);
   o.rt1 = float4(nm.y, nz, nm.x, 0.5f);
   o.rt2 = float4(out_alb, metallic);
   o.rt3 = half2(half(clamp(rough + 0.0625f, 0.0f, 1.0f)), half(em));
   return o;
}

/* ==================== 4. render.depth_clear_load ==================== */

struct CpDepthPC {
   float z;
};

static constant float2 kCpDepthQuad6[6] = {
   float2(0.0f, 0.0f), float2(0.5f, 0.0f), float2(0.5f, 0.5f),
   float2(0.0f, 0.0f), float2(0.5f, 0.5f), float2(0.0f, 0.5f)
};

vertex float4 cp_depth_vs(uint vid [[vertex_id]], constant CpDepthPC &pc [[buffer(0)]])
{
   float2 uv = kCpDepthQuad6[vid % 6u];
   return float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, pc.z, 1.0f);
}

/* ==================== 5. render.disjoint_att_barriers ==================== */

struct CpCdmFeedPC {
   uint pass_idx;
   uint seed;
};

kernel void cp_disjoint_cdm_comp(device float4 *entries [[buffer(0)]],
                                 constant CpCdmFeedPC &pc [[buffer(1)]],
                                 uint lid [[thread_position_in_threadgroup]])
{
   if (lid == 0u) {
      float r = float(((pc.seed + pc.pass_idx * 3u) & 31u) + 1u) * (1.0f / 32.0f);
      float g = float(((pc.seed * 3u + pc.pass_idx * 5u) & 31u) + 1u) * (1.0f / 32.0f);
      float b = float(((pc.seed * 7u + pc.pass_idx) & 31u) + 1u) * (1.0f / 32.0f);
      entries[pc.pass_idx] = float4(r, g, b, 1.0f);
   }
}

fragment float4 cp_disjoint_cdm_fs(device const float4 *entries [[buffer(0)]],
                                   constant uint &pass_idx [[buffer(1)]])
{
   return entries[pass_idx];
}
