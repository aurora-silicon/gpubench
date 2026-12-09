// SPDX-License-Identifier: GPL-2.0-only
// render.disjoint_att_barriers (kind=cdm_feed): fragment consumer reading the
// compute-written SSBO entry for this render pass.
#version 450

layout(set = 0, binding = 0) readonly buffer FeedBuf { vec4 entries[]; } feed;

layout(push_constant) uniform CdmFeedFragPC {
   uint pass_idx;
} pc;

layout(location = 0) out vec4 out_color;

void main()
{
   out_color = feed.entries[pc.pass_idx];
}
