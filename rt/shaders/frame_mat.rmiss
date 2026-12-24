// SPDX-License-Identifier: GPL-2.0-only
#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT vec2 hit;

void main() { hit = vec2(0.0); }
