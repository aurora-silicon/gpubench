// SPDX-License-Identifier: GPL-2.0-only
/* The output check's copy of the scene generator (common/scene.c), for the CPU reference
 * (common/rtcheck.c). The executors' scene.c is compiled with each platform's defaults: compilers
 * that fuse multiply-adds (arm64 GCC and Clang) and libm's float sin/cos give geometry that differs in
 * the last bits between builds. The reference geometry must be the same everywhere so that the
 * check's CRC is, so this copy is compiled without floating-point contraction and takes sinf, cosf and
 * tanf from the double-precision functions rounded to float. It differs from the executor's geometry
 * by about one float ulp, far inside the check's tolerance. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#include <math.h>

#define sinf(x) ((float)sin((double)(x)))
#define cosf(x) ((float)cos((double)(x)))
#define tanf(x) ((float)tan((double)(x)))
#define rt_scene_build rt_scene_ref_build
#define rt_scene_free rt_scene_ref_free
#define rt_scene_xform rt_scene_ref_xform
#define rt_scene_camera rt_scene_ref_camera
#define rt_scene_frame_ubo rt_scene_ref_frame_ubo
#define rt_gen_mesh rt_scene_ref_gen_mesh
#include "scene.c"
