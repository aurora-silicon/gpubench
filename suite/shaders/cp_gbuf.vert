// SPDX-License-Identifier: GPL-2.0-only
// render.gbuf_opaque vertex shader: draws deterministic integer-grid-aligned quads
// across a 16x10 tile grid with layered depths so draws create ~2-3x overdraw with
// zero subpixel edge ambiguity between Vulkan and Metal.
#version 450

layout(push_constant) uniform GbufPC {
   uint draw_id;
   uint mat_flags;
   uint seed;
   uint pad;
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) flat out uint v_draw_id;

const vec2 kQuad[6] = vec2[6](
   vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
   vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main()
{
   /* 16x10 grid of cells; draw_id cycles across cells with strictly decreasing depth. */
   uint cell = pc.draw_id % 160u;
   uint cx = cell & 15u;
   uint cy = cell >> 4u;
   vec2 c = kQuad[gl_VertexIndex % 6];
   /* Each draw covers a 2x2 cell block (clamped to screen) for realistic overdraw. */
   float x0 = float(cx) * (1.0 / 16.0);
   float y0 = float(cy) * (1.0 / 10.0);
   float x1 = min(1.0, float(cx + 2u) * (1.0 / 16.0));
   float y1 = min(1.0, float(cy + 2u) * (1.0 / 10.0));
   vec2 uv = vec2(mix(x0, x1, c.x), mix(y0, y1, c.y));
   float z = clamp(0.95 - float(pc.draw_id) * 0.0005, 0.05, 0.95);
   gl_Position = vec4(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, z, 1.0);
   v_uv = uv;
   v_draw_id = pc.draw_id;
}
