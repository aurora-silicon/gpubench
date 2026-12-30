# gpubench rt: ray-tracing benchmarks

A ray-tracing benchmark modelled on 3DMark Solar Bay, plus RT micro-benchmarks, with a Vulkan
executor (`gpubench-rt-vk`, Linux) and a Metal executor (`gpubench-rt-mtl`, macOS) that render the
same scene with the same parameters, data layouts, passes and timing method.

## The scene (`rt.scene`)

A procedural bay, generated identically by both executors from the parameters and a seed
(`common/scene.c`):

- **Water:** a 4x4 grid of patch meshes, one BLAS each. `dyn-patches` of them (the centre first)
  are deformed every frame by a compute shader (`deform`), and their BLASes are refit or rebuilt
  (`blas=refit|rebuild`).
- **Objects:** `instances` instances of `meshes` unique meshes (one BLAS each): spheres, towers, tori,
  displaced rocks and sails, each about `mesh-tris` triangles. A fraction `moving` of the instances
  spins and bobs; with `tlas=refit|rebuild` the TLAS is refit or rebuilt every frame.
- **Sails** are two-sided and, with `alpha=1`, alpha-tested: non-opaque geometry whose holes are
  evaluated per candidate hit (the any-hit path) in the ray queries and with `discard` in the
  raster pass.
- **Materials:** a fraction `reflective` of the surfaces (instances and water patches) reflects,
  with per-instance reflectivity and roughness. Rough surfaces jitter their reflection rays.

Per frame, five passes, each timed with GPU timestamps:

| Pass | Work |
| --- | --- |
| `update` | water deformation of the animated patches (compute) |
| `as` | BLAS refit/rebuild of the animated patches, then the TLAS build or refit |
| `raster` | G-buffer: albedo + roughness (RGBA8), normal + reflectivity (RGBA16F), depth (D32F, reversed Z) |
| `rt` | one invocation per pixel (8x8 groups): a shadow ray to the sun (`shadows=1`), and on reflective pixels `rpp` reflection rays with up to `bounces` bounces, each hit shaded with its own shadow ray. Inline ray queries (`VK_KHR_ray_query` / `metal::raytracing::intersection_query`), the Solar Bay approach. `trace=pipeline` (Vulkan only) does the same with a ray-tracing pipeline. |
| `composite` | direct light x shadow + reflection by reflectivity, sky, tone map; RGBA8 out |

Animation runs on a fixed time step (frame k is drawn at k/60 s): the water and the moving objects
animate per frame, while the camera stays at its frame-0 pose by default, so the work per frame
does not depend on how many frames a device renders in a window (`camera=orbit` makes it orbit).
After the timed windows a census frame, always frame 0, counts the rays (atomics, not in the timed
frames), measures the reflective pixel fraction and the image CRC, and can be written as PNG
(`--png`); the census is identical on every device.

### Output check (`check`, `common/rtcheck.h`)

The census frame also verifies the output, so every `rt.scene` row carries
`"check": {"valid": ..., "crc": ...}`. The exact image CRC cannot be the check: last-bit float
differences (G-buffer precision, traversal, and the compilers' fused multiply-adds in the shared scene
generator) make it differ between drivers and APIs, while each driver's own CRC is deterministic.
Instead:

- The census runs the reflection pass with a check variant of its pipeline (specialization
  constant / function constant `CHECK`; the timed frames' pipeline is compiled without it). For a
  fixed grid of up to 64 x 36 sample pixels it writes, after the ray counters, each pixel's
  coverage, primary shadow hit, reflective flag, ray counts and, for each reflection ray (the first
  16 of rpp x bounces), the hit instance and primitive and the hit's shadow result. The records and
  the image readback are poisoned before the census.
- After the census the CPU traces the same pixels against the same scene (frame-0 transforms, water
  deformed at t = 0, alpha holes, back-face culling of the raster pass), with its own BVH in double
  precision, and shades the paths as `shaders/rtshade.glsl` does. Its geometry comes from
  `common/scene_ref.c`, the scene generator compiled the same way on every platform.
- Every path is traced five times: as is, and with the primary ray, the surface normal and each hit
  normal nudged (2e-3 rad for the normal, about five times the RGBA16F G-buffer's error). An item
  is compared only where all five traces agree, so edges and silhouettes are skipped rather than
  failed.
- `valid`: every record written, at least half of the samples comparable, at most one plus 1% of
  the compared samples, reflection rays and reflection hits different, the reflective flag in the
  image alpha matching, the ray counters within 10% (+0.005 rays per pixel) of the CPU's estimate
  from the samples, and the reflective-pixel fraction within 0.03. An invalid row has
  `status: fail`.
- `crc`: the CRC of the CPU reference (coverage, shadow and reflective bits, ray counts and hit
  instances, with which of them are compared), not of the GPU output, so it is the same for every
  driver and API running the same configuration.

The CPU reference takes from 20 ms (`light`) to about 2 s (`extreme`) once per run, after the
census; it does not overlap any timed frame.

### Presets (`presets/presets.ini`)

| Preset | Resolution | Unique / instanced tris | Instances | Dynamics | Rays |
| --- | --- | --- | --- | --- | --- |
| `raster` | 1080p | 232K / 5.1M | 256 | none | none (no reflection, no shadow rays) |
| `light` | 720p | 32K / 262K | 64 | none | 30% reflective, 1 rpp, 1 bounce, no shadows, no alpha |
| `medium` (default) | 1080p | 232K / 5.1M | 256 | 4 patches refit, TLAS rebuild, 10% moving | 50% reflective, 1 rpp, 1 bounce, shadows, alpha |
| `solarbay` | 1440p | 349K / 9.2M | 384 | 8 patches refit, TLAS rebuild, 20% moving | 60% reflective, 1 rpp, 1 bounce, no shadows, alpha |
| `heavy` | 1080p | 609K / 15.4M | 512 | 16 patches refit, TLAS rebuild, 25% moving | 70% reflective, 2 rpp, 2 bounces, shadows, alpha |
| `extreme` | 1440p | 1.69M / 30.7M | 512 | 16 patches rebuilt, TLAS rebuild, 50% moving | 100% reflective, 4 rpp, 3 bounces, shadows, alpha |

(Triangle counts are what the generator produces for the preset; the record's `info.scene` has
the exact numbers.)

## Micro-benchmarks

- `rt.asbuild`: one acceleration-structure build per submission. `kind=blas` builds a
  `tris`-triangle displaced-sphere BLAS (`build=fasttrace|fastbuild`), `kind=refit` updates it,
  `kind=tlas` builds a TLAS of `tris` instances of a 1K-triangle BLAS. Metrics: `mtri_s` /
  `minst_s` from the GPU time, `gpu_us`, `us_per_submit`, plus AS and scratch sizes.
- `rt.rays`: one dispatch of `rays` (default 256K) closest-hit ray queries per submission against
  the static scene of the preset, opaque traversal. `kind=coherent` = pinhole camera rays,
  `kind=incoherent` = random origins and directions. Depths 1..64 (ring of N submissions in
  flight). Metrics: `mrays_s` (wall clock), `mrays_s_gpu`, `us_per_submit`, `gpu_us`,
  `gpu_gap_us`.
- `rt.frame`: one 1920x1200 frame of rays per submission that depends on how well the
  driver uses the ray flags (Vulkan only so far). Per pixel: a camera ray and an incoherent bounce ray
  (closest hit, back faces culled) and a shadow ray (terminate on first hit), against the static scene
  of the preset. `kind=const`: ray queries with Opaque | SkipAABBs and every flag a constant.
  `kind=dynamic`: the same, but the cull and early-exit bits come from push constants, as in a shared
  trace function. `kind=pipeline`: a ray-tracing pipeline with every flag from push constants, an alpha
  test in the any-hit shader for the camera and shadow rays, and bounce rays that cull non-opaque geometry.
  `kind=materials`: the same rays with eight closest-hit shaders and a hit record per instance. Each
  shader reads its record, the triangle's indices and its three vertices, then shades in its own way,
  so rays of one subgroup run different shaders. It shows what a driver makes of code that hit shaders share.
  Metrics: `us_per_submit` (primary), `mpix_s`, `gpu_us`. After the run the rays of one frame are
  traced again with the culls, alpha test and commits in a shader; the row fails if more than
  0.01% of the pixels differ. For `kind=materials` a pixel also differs if a hit ran the wrong
  closest-hit shader or if the vertices it read don't give the hit point.
- `rt.trav`: the same dispatch against synthetic geometry that isolates one traversal step
  (`common/trav.h`): `kind=miss` (rays miss the root box), `single` (one large triangle every ray
  hits), `comb` (`tris` stacked triangles that every ray enters but misses), `grid` (`tris` small
  triangles tiling a square, one hit per ray) and `gap` (`tris` planes whose boxes leave a gap of
  `eps` beside the rays, which measures how tightly child boxes are encoded). Metrics as `rt.rays`.

- `rt.asupdate`: the ray-tracing frame of GTA V Enhanced, about 200 bottom-level updates a frame
  (`common/asupdate.h`). `count` (default 207) updatable BLAS of 108 to 6000 triangles in one to four
  geometries each (338,468 triangles at 207) are updated in place every frame, then a TLAS over one
  instance per BLAS is rebuilt. Each frame first copies its pose (A on even frames, B on odd) into
  the live vertex buffer. `place=packed` (default) puts every BLAS, its update scratch and a 256-byte
  guard one after another in one buffer, with each BLAS at a 256-byte aligned address that is never
  1 KiB aligned, and the TLAS instances hold the addresses `vkGetAccelerationStructureDeviceAddressKHR`
  returns: the layout vkd3d-proton gives D3D12 structures. `place=separate` gives each BLAS its own
  buffer. `batch=1` (default) records every update in one `vkCmdBuildAccelerationStructuresKHR` call,
  `batch=0` one call each. Metal places structures itself (`packed` allocates them from one heap) and
  refits one structure per call, so `batch` does not change the Metal work. Metrics: `gpu_update_us`
  (the update call or calls, the primary metric with timestamps), `gpu_tlas_us`, `gpu_us`, `mtri_s`
  (updated triangles per second), `us_per_submit`. After the measured stream drains, the `rt.trav`
  shader traces its last TLAS. Two further untimed submissions exercise both pose transitions,
  with a trace after each. Every checked ray must match its frame's analytic hit distance or the
  exact miss value of -1. Every update scratch guard must retain its original value. A structure that is not really
  updated, keeps stale bounds, overruns its update scratch or is referenced at the wrong address fails
  the check (or loses the device).

  `op=build` models the frames where GTA V Enhanced builds new bottom-level structures, about 20 a
  frame and hundreds after a camera cut, each in its own call: every frame builds every BLAS anew
  (`PREFER_FAST_TRACE | ALLOW_COMPACTION`, its own scratch region and guard) instead of updating it,
  and follows each build with the post-build info vkd3d-proton records for a new D3D12 structure: a
  barrier, `vkCmdWriteAccelerationStructuresPropertiesKHR` of the compacted size into a query and
  `vkCmdCopyQueryPoolResults` into a buffer. Use `batch=0` for the game's one call per structure
  (`batch=1` builds them all in one call, then one query). Metal builds each structure and writes its
  compacted size (`writeCompactedAccelerationStructureSize`) in the same encoder. `gpu_update_us` is
  then the builds and their queries. The check adds: every copied compacted size must be nonzero and
  at most the structure's size. Example (one steady GTA V frame): `--param op=build --param count=24
  --param batch=0`.

- `rt.rayflags` (Vulkan-only): one dispatch of `rays` (default 256K) inline ray queries against
  `layers` (default 32, multiple of 4, 4..128) overlapping tilted triangle layers across four TLAS
  instances (`common/rayflags.h`). Every hit ray's nearest intersection sits deeper than every
  layer's minimum Z bound, so closest-hit traversal cannot Z-prune the stack. Isolates hardware
  ray-flag filtering and compact Profile 1 SCS traversal (`opaque_first_cull_back`,
  `opaque_cull_back`, `opaque_cull_front`, `opaque_first`, `cull_no_opaque_cull_back`,
  `dynamic_flags`, and the `opaque_none` compact-SCS baseline) against the explicit 304 B/thread
  candidate/any-hit contrast path (`anyhit_fallback`). Metrics as `rt.rays`. After the measured
  stream drains, slot 0 is poisoned with NaN, re-dispatched once, and verified analytically against
  the exact layer equations (`check.valid`). Metal prints a skip.

## Executor interface

Both executors implement the suite's interface (`suite/README.md`, "Executor interface") and print
one `gpubench-result/1` line per configuration on stdout (`records/SCHEMA.md`); everything else
goes to stderr.

```
gpubench-rt-vk --info | --list
gpubench-rt-vk --test rt.scene --param preset=medium [--param rpp=4 ...] [--depths 1,2,3]
gpubench-rt-vk --test rt.asbuild --param kind=blas --param tris=262144
gpubench-rt-vk --test rt.rays --param kind=incoherent --depths 1,2,4,8,16,32,64
gpubench-rt-vk --test rt.trav --param kind=comb --param tris=64
gpubench-rt-vk --test rt.asupdate --param count=207 --param place=packed --param batch=1 --depths 1,2
gpubench-rt-vk --test rt.rayflags --param kind=opaque_first_cull_back --param layers=32 --depths 1,4
   [--warmup-ms N] [--runs N] [--run-ms N] [--timestamps on|off] [--device N]
```

Convenience spellings: `--preset X` is `--param preset=X`, and `--rpp 4` is `--param rpp=4` for
every parameter. Run controls that do not change the work: `--png PATH`, `--shader-stats`
(per-pipeline compiler statistics from `VK_KHR_pipeline_executable_properties`), `--frames N`
(fixed number of frames per window, for short checks), `--tag T`, `--preset-file`,
`--list-presets`.

Scene parameters: `res` (WxH or 720p/1080p/1440p/2160p), `mesh-tris`, `meshes`, `instances`,
`water-tris`, `blas` (static|refit|rebuild), `dyn-patches`, `tlas` (static|refit|rebuild),
`moving`, `reflective`, `rpp`, `bounces`, `shadows`, `tmax`, `alpha`, `trace` (query|pipeline),
`seed`.

### Timing method (both executors)

- Depth N = frames (submissions) in flight on one queue: before recording frame k the CPU waits
  for frame k-N (Vulkan: timeline semaphore value k-N; Metal: `waitUntilCompleted` on command
  buffer k-N). Every frame is recorded fresh. The scene's frames depend on each other (shared
  vertex buffer, TLAS and G-buffer): Vulkan puts a full memory barrier at the top of each frame,
  Metal relies on its default hazard tracking, which orders the same accesses.
- Warm-up (default 1.5 s), then 5 untimed windows of 1 s (a window also lasts until it has seen
  two completions, so frames slower than the window still give a rate): `fps` per window, `frame_ms` (observed
  completion to completion), `fps_1pct_low` (mean of the slowest 1% of frame intervals, per
  window), `latency_us`, `record_cpu_us`, `submit_cpu_us`.
- Then 3 timed windows with GPU timestamps around every pass: `gpu_update_us`, `gpu_as_us`,
  `gpu_raster_us`, `gpu_rt_us`, `gpu_composite_us`, `gpu_us` (whole frame), `fps_timed`, and
  `mrays_s` = rays per frame (census) / RT pass time. Vulkan: `vkCmdWriteTimestamp2` between the
  passes; pass i = stamp(i+1) - stamp(i). Metal: counter sample buffers at encoder boundaries
  (`MTLCounterSamplingPointAtStageBoundary`), with the same boundary arithmetic; Metal also
  reports `gpu_cb_us` (`GPUEndTime - GPUStartTime`).
- With `--stamps frame`, Metal measures `gpu_us` from the first encoder's start to the last
  encoder's end. It also samples the start of the final composite pass because an end-only
  compute sample can fail the command buffer. That extra sample is discarded. Allow for its
  cost when comparing timestamp overhead with Vulkan, which takes just the two frame samples.
  If no valid counter samples are available, Metal falls back to command-buffer timing.
- AS build flags map one to one: `static` = PREFER_FAST_TRACE / `MTLAccelerationStructureUsageNone`,
  `refit` = ALLOW_UPDATE / `Refit`, `rebuild` = PREFER_FAST_BUILD / `PreferFastBuild`. Opaque
  geometry is marked opaque on both sides; the sails are non-opaque with no duplicate any-hit.

## Building

Linux (from the repository root, or standalone):

```
cmake -S rt -B build/rt -G Ninja && ninja -C build/rt       # -> build/rt/bin/gpubench-rt-vk
```

Needs a C11 compiler, `glslangValidator` and the Vulkan loader; the Vulkan headers are vendored in
`rt/third_party` (override with `-DGB_VULKAN_INCLUDE=...`). The SPIR-V and the preset table are
embedded in the binary.

macOS: `rt/metal/build.sh [out-dir]` (arm64, deployment target 14.0, Xcode command-line tools).
The MSL (`shaders/rt.metal`) is embedded and compiled at startup; `RT_METALLIB=1` also builds
`gpubench-rt-mtl.metallib`, which the binary prefers when it sits next to it.

## Running

```sh
# One Vulkan configuration, with a census image.
build/bin/gpubench-rt-vk --preset solarbay --png /tmp/scene.png

# RT chunks through the shared record runners.
tools/run-linux.sh --device my-device --chunks rt-scene-a,rt-asbuild,rt-rays
tools/run-macos.sh --device my-device --chunks rt-scene-a,rt-asbuild,rt-rays

# Analyse a completed parameter sweep.
rt/tools/sweep.py analyze RECORD/results.jsonl --markdown
```

The standalone plan and record helpers are also available under `rt/tools/`. Set `RTB_NO_RT=1` only for a raster/composite functional check on a device without ray queries; this changes the workload and is excluded from RT performance comparisons.

## Notes on the implementations

- hk (Mesa tip `bfb73507d0`) on G17P lowers ray queries to the native Gen1 traversal
  (`agx_nir_lower_gen1_ray_query`, SCS-staged hardware traversal) and builds native-layout
  acceleration structures (`bvh/agx3_*.comp`); see `FAIRNESS.md`.
- Metal has no ray-tracing pipeline, so `trace=pipeline` is Vulkan only (Metal prints a skip).
- `--window` (Vulkan only) shows the scene in a Wayland window for tweaking; it produces no
  record.

## Files

- `common/`: parameters and presets, scene generator, `rt.trav`, `rt.asupdate` and `rt.rayflags` geometry and
  checks, the output check's CPU reference (`rtcheck.c`, `scene_ref.c`), JSON/record helpers, PNG
  writer (shared by both executors).
- `shaders/`: GLSL (`*.comp`, `*.vert`, `*.frag`, `rtpipe.*`, includes `*.glsl`) and the MSL twin
  `rt.metal` (one function per GLSL shader, same algorithm and layouts).
- `vulkan/`: the Vulkan executor. `metal/`: the Metal executor and its build script.
- `presets/presets.ini`, `plan.txt`: presets and the standard rt plan.
- `tools/`: plan/record runners, parameter sweeps, record import, and comparison/report helpers.
- `FAIRNESS.md`: workload equivalence and comparison limits.
