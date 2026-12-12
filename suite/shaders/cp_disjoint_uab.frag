// SPDX-License-Identifier: GPL-2.0-only
// render.disjoint_att_barriers (kind=disjoint_uab): fragment shader sampling a
// read-only UPDATE_AFTER_BIND sampled-image descriptor array unrelated to the
// disjoint render targets. Guards against blanket WAR fallbacks when a bindless
// heap is bound alongside narrowed COLOR_ATTACHMENT_OUTPUT barriers.
#version 450

layout(set = 0, binding = 0) uniform sampler2D uab_tex[16];

layout(push_constant) uniform DisjointUabPC {
   vec4 color;
   uint slot;
} pc;

layout(location = 0) out vec4 out_color;

void main()
{
   vec4 t = textureLod(uab_tex[pc.slot & 3u], vec2(0.5, 0.5), 0.0);
   out_color = vec4(clamp(pc.color.rgb * 0.5 + t.rgb * 0.5, vec3(0.0), vec3(1.0)), 1.0);
}
