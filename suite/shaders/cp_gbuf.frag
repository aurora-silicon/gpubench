// SPDX-License-Identifier: GPL-2.0-only
// render.gbuf_opaque fragment shader: Cyberpunk 2077 4-MRT opaque G-buffer layout
// (R10G10B10A2 x2 + RGBA8 + RG16F + D32F).
// Exercises explicit 2D textureGrad (banked 2D LOD_GRAD), compact 1/2/3-channel masked
// texture destinations, branch + post-branch repeated expression hoisting, and RG16F narrowing.
#version 450

layout(set = 0, binding = 0) uniform sampler2D norm_tex;
layout(set = 0, binding = 1) uniform sampler2D rough_tex;
layout(set = 0, binding = 2) uniform sampler2D albedo_tex;

layout(push_constant) uniform GbufPC {
   uint draw_id;
   uint mat_flags;
   uint seed;
   uint pad;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 1) flat in uint v_draw_id;

layout(location = 0) out vec4 rt0_normal;   /* R10G10B10A2_UNORM */
layout(location = 1) out vec4 rt1_tangent;  /* R10G10B10A2_UNORM */
layout(location = 2) out vec4 rt2_albedo;   /* R8G8B8A8_UNORM */
layout(location = 3) out vec2 rt3_rough_em; /* R16G16_SFLOAT */

void main()
{
   /* Texel-center UV for deterministic NEAREST 2D textureGrad across GPUs. */
   uvec2 px = uvec2(gl_FragCoord.xy);
   uint tx = (px.x + v_draw_id * 3u) & 63u;
   uint ty = (px.y + v_draw_id * 5u) & 63u;
   vec2 tuv = vec2((float(tx) + 0.5) * (1.0 / 64.0), (float(ty) + 0.5) * (1.0 / 64.0));
   vec2 ddx = vec2(1.0 / 64.0, 0.0);
   vec2 ddy = vec2(0.0, 1.0 / 64.0);

   /* Explicit 2D textureGrad with 2-ch, 1-ch, and 3-ch masked reads. */
   vec2 nm = textureGrad(norm_tex, tuv, ddx, ddy).rg;
   float rough = textureGrad(rough_tex, tuv, ddx, ddy).r;
   vec3 alb = textureGrad(albedo_tex, tuv, ddx, ddy).rgb;

   /* Branch + post-branch repeated expression (target for cross-branch hoisting). */
   vec3 tint = vec3(0.0);
   if ((pc.mat_flags & 1u) != 0u) {
      float shared_mod = fma(abs(nm.x - 0.5), 1.5, 0.25) * (rough + 0.125);
      tint = alb * (shared_mod * 0.5) + vec3(nm.y * 0.125);
   }
   float post_mod = fma(abs(nm.x - 0.5), 1.5, 0.25) * (rough + 0.125);

   float nz = sqrt(max(0.0625, 1.0 - (nm.x * nm.x + nm.y * nm.y) * 0.25));
   float seed_bias = float(pc.seed & 15u) * (1.0 / 64.0);
   vec3 out_alb = clamp(alb * 0.5 + tint * 0.5 + vec3(seed_bias, post_mod * 0.25, 0.0),
                        vec3(0.0), vec3(1.0));
   float metallic = clamp(rough * 0.5 + nm.y * 0.25, 0.0, 1.0);
   float em = clamp(post_mod * 0.75 + seed_bias, 0.0, 2.0);

   rt0_normal = vec4(nm.x, nm.y, nz, 1.0);
   rt1_tangent = vec4(nm.y, nz, nm.x, 0.5);
   rt2_albedo = vec4(out_alb, metallic);
   rt3_rough_em = vec2(clamp(rough + 0.0625, 0.0, 1.0), em);
}
