// SPDX-License-Identifier: GPL-2.0-only
#version 450
// render.shadow pos=matrix: shadow_depth.vert with the position built like a Direct3D game's under DXVK. It is
// invariant and goes through a world and a view-projection matrix. The matrices undo each other, so the image
// is the same.
layout(push_constant) uniform PC {
   uint cascade;
   uint res;
   layout(offset = 16) vec4 world[3];      // rows
   vec4 view_proj[4];  // columns
} pc;
layout(location = 0) out vec2 v_uv;
invariant gl_Position;

void main()
{
   uint i = uint(gl_InstanceIndex);
   uint cell = i & 1023u;
   uint gx = cell & 31u;
   uint gy = cell >> 5;

   const vec2 corners[6] = vec2[6](
      vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
      vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
   );
   vec2 corner = corners[gl_VertexIndex % 6];
   vec2 uv = (vec2(float(gx), float(gy)) + corner) * (1.0 / 32.0);
   bool caster = (((gx + gy + pc.cascade) & 1u) == 0u);
   float z = caster ? ((i < 1024u) ? (0.30 + 0.05 * float(pc.cascade))
                                   : (0.60 + 0.05 * float(pc.cascade)))
                    : 0.85;
   vec4 p = vec4(uv, z, 1.0);
   vec3 w = vec3(dot(pc.world[0], p), dot(pc.world[1], p), dot(pc.world[2], p));
   gl_Position = pc.view_proj[0] * w.x + pc.view_proj[1] * w.y + pc.view_proj[2] * w.z + pc.view_proj[3];
   v_uv = corner;
}
