// SPDX-License-Identifier: GPL-2.0-only
#version 460
// rt.frame kind=materials: one module, specialized into MATERIALS different closest-hit shaders. As in
// games, each starts with the same loads (shader record, indices, three vertices) and then shades in
// its own way, so a subgroup whose rays hit several materials runs the common part once per material
// unless the driver shares it.
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_buffer_reference : require
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(constant_id = 0) const uint MATERIAL = 0u;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Indices { uint i[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Vertices { Vertex v[]; };
layout(shaderRecordEXT, std430) buffer RECORD { Indices indices; Vertices vertices; vec4 albedo; vec4 params; } rec;

layout(location = 0) rayPayloadInEXT vec2 hit;
hitAttributeEXT vec2 bary;

float value_noise(vec3 p)
{
   vec3 c = floor(p), f = fract(p);
   uvec3 u = uvec3(ivec3(c));
   uint s = u.x * 73856093u ^ u.y * 19349663u ^ u.z * 83492791u;
   float a = float(pcg(s) >> 8) * (1.0 / 16777216.0), b = float(pcg(s + 1u) >> 8) * (1.0 / 16777216.0);
   return mix(a, b, f.x * f.y * f.z);
}

float shade(vec3 p, vec3 n, vec2 uv)
{
   float l = max(dot(n, vec3(0.48, 0.8, 0.36)), 0.0), v = abs(dot(n, gl_WorldRayDirectionEXT));
   float base = dot(rec.albedo.rgb, vec3(0.2126, 0.7152, 0.0722)), rough = rec.params.y;
   switch (MATERIAL) {
   case 0u: return base * (l + 0.1);
   case 1u: return base * l + pow(v, mix(64.0, 4.0, rough));
   case 2u: return base * (fract((floor(uv.x * 8.0) + floor(uv.y * 8.0)) * 0.5) == 0.0 ? l : 0.6 * l + 0.1);
   case 3u: return base * l * (0.5 + 0.5 * sin(uv.y * 75.0 + 4.0 * value_noise(p)));
   case 4u: return mix(base, 1.0, pow(1.0 - v, 5.0)) * l;
   case 5u: return base * l * value_noise(p * 3.0) + rough * value_noise(p * 7.0);
   case 6u: return base * exp(-v * 2.0) + sqrt(l) * 0.3;
   default: {
      float s = 0.0, w = 0.5;
      for (int i = 0; i < 4; i++, w *= 0.5, p *= 2.0) s += w * value_noise(p);
      return base * s * (l + 0.2);
   }
   }
}

void main()
{
   uint first = uint(gl_PrimitiveID) * 3u;
   Vertex a = rec.vertices.v[rec.indices.i[first]], b = rec.vertices.v[rec.indices.i[first + 1u]],
          c = rec.vertices.v[rec.indices.i[first + 2u]];
   vec3 w = vec3(1.0 - bary.x - bary.y, bary);
   vec3 p = gl_ObjectToWorldEXT * vec4(mat3(a.px, a.py, a.pz, b.px, b.py, b.pz, c.px, c.py, c.pz) * w, 1.0);
   vec3 n = normalize(gl_ObjectToWorldEXT *
                      vec4(mat3(a.nx, a.ny, a.nz, b.nx, b.ny, b.nz, c.nx, c.ny, c.nz) * w, 0.0));
   vec2 uv = mat3x2(a.u, a.v, b.u, b.v, c.u, c.v) * w;
   // For the check: the material in the integer part, or -1 if the record and the vertices are not this hit's.
   vec3 q = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
   bool same = distance(p, q) <= 1e-3 * (1.0 + length(q));
   hit = vec2(gl_HitTEXT, same ? float(MATERIAL) + 0.5 * clamp(shade(p, n, uv), 0.0, 1.0) : -1.0);
}
