// SPDX-License-Identifier: GPL-2.0-only
// render.depth_clear_load vertex shader: draws a deterministic upper-left quadrant
// [0, w/2) x [0, h/2) at push-constant depth z into a depth-only render target.
#version 450

layout(push_constant) uniform DepthPC {
   float z;
} pc;

const vec2 kQuad[6] = vec2[6](
   vec2(0.0, 0.0), vec2(0.5, 0.0), vec2(0.5, 0.5),
   vec2(0.0, 0.0), vec2(0.5, 0.5), vec2(0.0, 0.5)
);

void main()
{
   vec2 uv = kQuad[gl_VertexIndex % 6];
   gl_Position = vec4(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, pc.z, 1.0);
}
