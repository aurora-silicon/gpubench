// SPDX-License-Identifier: GPL-2.0-only
// rt.frame: what every kind traces per pixel. A camera ray and an incoherent bounce ray from the
// hit (closest hit), then a shadow ray from the bounce hit (first hit). The includer defines
// trace_closest(origin, direction, flags) and trace_shadow(origin, direction).
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
// x: camera ray distance, y: bounce ray distance (negative: the bounce hit is in shadow); 0: miss.
layout(std430, set = 0, binding = 1) buffer OUT { vec2 result[]; };
layout(push_constant) uniform PC {
   vec4 eye;      // xyz, w = tmax
   vec4 fwd;      // camera forward
   vec4 right;    // camera right * tan(fov/2) * aspect
   vec4 up;       // camera up * tan(fov/2)
   uint width, height, camera_flags, bounce_flags, shadow_flags;
} pc;

// kind=materials: closest-hit shaders; the TLAS's instance i uses number i % MATERIALS (micro_vk.c).
const uint MATERIALS = 8u;

const vec3 SUN = vec3(0.48, 0.8, 0.36);

vec3 camera_dir(uvec2 px)
{
   vec2 ndc = (vec2(px) + 0.5) / vec2(float(pc.width), float(pc.height)) * 2.0 - 1.0;
   return normalize(pc.fwd.xyz + ndc.x * pc.right.xyz - ndc.y * pc.up.xyz);
}

vec3 bounce_dir(uint id, vec3 d)
{
   vec3 b = rand_dir(id);
   return dot(b, d) > 0.0 ? -b : b;   // leave on the side the ray came from
}

// Start just in front of the hit.
vec3 hit_point(vec3 o, vec3 d, float t) { return o + d * (t * 0.999); }

// Alpha test of the non-opaque triangles: a checkerboard over each triangle.
bool cutout(vec2 bary)
{
   vec2 c = floor(bary * 4.0);
   return fract((c.x + c.y) * 0.5) != 0.0;
}
