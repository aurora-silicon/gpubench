// SPDX-License-Identifier: GPL-2.0-only
#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT float hit_t;

void main() { hit_t = gl_HitTEXT; }
