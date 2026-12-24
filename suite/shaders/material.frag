// SPDX-License-Identifier: GPL-2.0-only
#version 450
#extension GL_GOOGLE_include_directive : require
// render.material: a large material shader. See material_body.glsl.
layout(set = 0, binding = 0, std140) uniform Table { uvec4 d[1024]; } table;
layout(push_constant) uniform PC { uint seed; uint pad[3]; } pc;
layout(location = 0) out vec4 o;
#define U(i) uint(i)
#define DX(i) table.d[i].x
#define DY(i) table.d[i].y
#define DZ(i) table.d[i].z
#include "material_body.glsl"
void main()
{
   uint h = uint(gl_FragCoord.x) + (uint(gl_FragCoord.y) << 12u) + (pc.seed << 24u);
   uint scale = DX(0);
   MATERIAL
   o = unpackUnorm4x8(h);
}
