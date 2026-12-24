# gpubench standard suite

A small, fixed set of GPU benchmarks for the Linux driver stack (Mesa hk, the
Aurora DRM kernel driver and the GPU firmware interface), each with a Vulkan
executor (Linux) and a Metal executor (macOS) that do the same work with the
same dimensions and the same timing method.

It is not a conformance suite and not a shader compiler test. Shaders are
deliberately trivial and are checked to compile to near-identical G17P code on
both sides (see `FAIRNESS.md`). What differs between the two columns of a
comparison is the submission, completion, scheduling and memory-management
path: that is what the suite measures.

## Tests

| Test | What it does per submission | What it isolates |
| --- | --- | --- |
| `submit.empty` | one empty command buffer | submit ioctl, fence/timeline signal, completion IRQ path, CPU wake-up |
| `compute.light` | 1 workgroup x 32 threads, one store each | per-dispatch kernel/firmware overhead, round-trip latency |
| `compute.heavy` | `kind=alu`: 1024 x 256 threads, 8 FMA chains x 512 iterations (2.1 GFLOP); `kind=bw`: 64 MiB read + 64 MiB write (float4) | scheduling and GPU feed under load; throughput vs depth |
| `render.light` | 64x64 RGBA8 pass, load-op clear, `kind=tri` 1 triangle or `kind=clear` none | render-pass / tiler / firmware render path, render pairs |
| `render.heavy` | `kind=fill`: 16 blended full-screen layers at 720p/1080p/2160p; `kind=geom`: 262144 small opaque triangles at 1080p | fill and geometry throughput, render scheduling at depth |
| `render.tvb` | 1080p pass with N long thin triangles (8K/32K/128K) that cross many tiles; `dim=N` renders into an N x N target instead (Vulkan) | tiler memory (TVB) overflow, partial renders, heap growth; cold first-pass cost |
| `sync.signal` | `kind=host`: CPU signals a semaphore a parked submission waits on; `kind=queue`: two queues ping-pong a semaphore (`sema=timeline` or `binary`) | wait-before-signal path, cross-queue dependency latency |
| `mem.buffer` | create+allocate+bind, map, touch every 16 KiB page, unmap, free; plus a full alloc -> GPU fill -> wait -> free cycle; 4 KiB .. 64 MiB | GEM/VM bind, mmap, page-fault and free path |
| `mem.image` | same for 2D RGBA8 images 256^2 .. 4096^2, cycle = alloc -> clear pass -> wait -> free | image allocation, layout and first-use path |
| `copy.bw` | 64 MiB `kind=buf2buf`, `buf2img` (4096x4096 RGBA8) or `fill` | copy/blit bandwidth |
| `diag.fill` | `vkCmdFillBuffer` / `fillBuffer` of `size_mib` (1..1024, default 64) MiB; `init=1` fills the buffer once before timing, `storage=private\|shared` picks device-local or host-visible memory | fill bandwidth against first-touch page cost and memory placement (diagnostic, not in the plan) |
| `concurrent.cr` | `mode=queues`: compute.heavy and render.heavy on two queues, alone and together; `mode=interleave`: compute.light and render.light alternating on one queue | compute/render overlap; render<->compute switch cost |
| `idle.wake` | one compute.light submission after `gap_ms` (2, 20, 200) of GPU idle, then one immediately after | GPU power-down / wake-up path in firmware and kernel (`wake_cost_us`) |
| `query` | compute.light with start/end timestamps (`kind=timestamp`) or render.light with an occlusion query (`kind=occlusion`), plus result readback | query/timestamp overhead and readback |
| `queue.churn` | Vulkan-only: create a `VkDevice` with `queues` (1..8, default 4) queues, submit one `kind=compute` or `kind=render` pass per queue, wait, check output (compute), destroy; `--depths` sets concurrent worker threads (`workers`, default 1,4; reported `depth = workers * queues`) | context and queue allocation/teardown overhead (`us_per_cycle`, `create_us`, `submit_us`, `destroy_us`) |
| `queue.rebind` | Vulkan-only: `--depths` sets concurrent processes (`procs`, default 1,6; reported `depth = procs * queues * inflight`), each with `queues` (1..8, default 7) queues submitting `inflight` (1..4, default 2) mixed compute-dispatch + graphics-draw batches chained by binary semaphores, with per-iteration compute and render pixel checks | physical queue rebind coherency and shared compute/render work-state lifetimes (`us_per_iter`, `us_per_submit`, `iter_us`) |
| `render.storage_meta_discard` | Vulkan-only: `passes` (1..128, default 16) repeated `UNDEFINED -> GENERAL` layout transitions + full-screen `imageStore` dispatches onto a compressed `VK_IMAGE_CREATE_ALIAS_BIT` storage+color image at `res` (`native\|half\|1080p\|720p`, default `half`) | discard-transition metadata fast-clear cost on compressed storage images (`us_per_pass`); the newest submission's image is checked against a CPU reference within one unorm step |
| `render.aliased_heap_pipeline` | Vulkan-only: `passes` (2..128, default 16) alternating `LOAD_OP_LOAD` render passes onto two disjoint `VK_IMAGE_CREATE_ALIAS_BIT` color attachments sub-allocated from one image-only `VkDeviceMemory` heap with `GENERAL <-> COLOR_ATTACHMENT_OPTIMAL` layout transitions and `ALL_COMMANDS` barriers at `res` (default `1080p`) | alias-heap `HK_SYNC_GFX_MEM` / TA-pipelining serialization and non-overlapping `ALIAS_BIT` pass-merge splits (`us_per_pass`); both targets are checked against a CPU blend reference within two unorm steps |
| `render.gbuf_pre_gfx` | Vulkan-only, `--mode queue`: one `vkQueueSubmit2` per batch of `cbs` (2..16, default 6) primary command buffers sharing four color targets and `D32_SFLOAT` depth at `res` (default `1080p`). Consecutive passes load prior attachments and alternate depth writes. `kind=skinning` adds a buffer-only compute dispatch and dependency before each draw, while `kind=direct` draws immediately. After timing, the final `R32_SFLOAT` target is checked against a CPU reference. | cross-CB render packing and pre-graphics compute hoisting (`us_per_cb`) |
| `compute.tile_reduce` | one dispatch of `tile` x `tile` workgroups (`tile` 8, 16 or 32, default 16) over an R32_UINT image at `res` (`native` 3024x1964, `half`, `1080p`, `720p`; default `native`). Each workgroup reads its texels with `texelFetch` behind an `all()` bounds test, reduces them to (min, max, sum) through an interleaved min/max array and a sum array in shared memory in log2(`tile`^2) barrier-separated stages, lower lane first, and lane 0 stores the tile's result to an RGBA32UI image. Each queue slot has a private output, poisoned before each measurement window and compared with a CPU reference after the window drains. `tile=16` is the per-frame reduction of GTA V Enhanced; its SPIR-V is version 1.3 (from SPIR-V 1.6 on, a compute shader's subgroup size may vary by default). | ordered shared-memory tile reductions and compilers that turn them into subgroup shuffles (`mpix_s`) |
| `compute.small_dispatches` | `count` (1..4096, default 300) dispatches of `groups` (1..4096, default 21) 32-thread workgroups recorded back to back with no barrier, each writing its own slice of the queue slot's private storage buffer (push-constant base). `pre` (0, 32 or 128, default 128) uniform multiply-adds read only the uniform buffer, so a driver may compute them once per dispatch; each slot's buffer is poisoned before a measurement window and checked word for word against a CPU reference after the window drains. GTA V Enhanced's per-frame skinning compute is about 300 such dispatches of 1..147 workgroups. Metal uses a concurrent compute encoder. | fixed per-dispatch cost of small dispatches and of per-dispatch (preamble) work (`mdisp_s`) |
| `render.ts_query_passes` | Vulkan-only: `passes` (1..128, default 16) consecutive render passes on one RGBA8 target (`res=256x256` or `native` 3024x1964), 4 draws each, with a `BOTTOM_OF_PIPE` timestamp after every pass and one `TOP_OF_PIPE` before the first (`mode=ts`), plus a `vkCmdCopyQueryPoolResults` of all of them (`mode=ts_copy`; `mode=none` drops the queries). `shape=dxvk` adds a 1-workgroup dispatch followed by two back-to-back `ALL_COMMANDS` timestamps every 4 passes, the DXVK pattern. The check requires every copied timestamp non-zero and in recording order | cost of application timestamps between render passes: whether a timestamped pass still merges with the next one, and whether back-to-back stamps after a dispatch take extra command streams (`us_per_pass`) |
| `render.shadow` | Vulkan: four 2D-array shadow cascades (`res`, `inst` quads each, `mode=depth_only` or `alpha_test`, `fmt=d32f` or `d16`), then a PCF receiver pass. `pos=matrix` (default `direct`) computes the same positions through a world and a view-projection matrix and marks them invariant, as DXVK does for Direct3D games; use `inst=16384 res=256` to make it vertex-bound | shadow map rendering and position math (`mtri_s`, `gpix_s`) |
| `render.dx11_draws` | Vulkan-only: `draws` (1..16384, default 1200) 4-triangle draws, each with a new dynamic uniform offset for the vertex constants (`bind=dynoff`), plus a vertex-buffer rebind (`dynoff_vb`), or a vertex push-constant update instead (`push`); the fragment shader reads a second dynamic uniform buffer whose offset moves every 64 draws (the material). `progs` (1..4) switches among pipelines every 32 draws. `target=color` renders colour + D32 at `res`; `target=shadow` is depth-only 2048x2048 and `target=shadow_atlas` depth-only 1024x4096 | per-draw state republish of a DX11-style draw stream and depth-only shadow draws (`ns_per_draw`, `kdraws_s`) |
| `render.tiny_passes` | Vulkan-only: a bloom chain of `passes` (4..256, default 20) single-draw render passes walking down and up a 5-level `fmt` (`b10g11r11` or `rgba16f`) pyramid from `base` (`1134x736` or `2268x1473`), alternating `LOAD` and `CLEAR`, then one 3024x1964 composite pass | fixed cost of a render pass that holds one draw (`us_per_pass`) |
| `compute.volumetric_fog` | `4x4x4` froxel volumetric scattering/extinction compute at `grid=full` (320x200x96 = 80x50x24 groups, 6.144M threads) or `grid=half` (160x100x48, default `half`), looping over `lights` (1..32, default 12) structured 64-byte light records with non-16B-aligned scalar fields, dense masked 3D+2D texture reads, uniform-only preamble math, high bitfield masks, and RGBA16F output; each queue slot's 3D output is poisoned and verified against a CPU reference | dense-sampled compute register caps/remat/in-loop spilling, compact masked texture destinations, preamble allocation, load ordering, bitmask lowering, and fp16 narrowing (`mvox_s`) |
| `compute.tiled_lighting` | `8x8` screen-space tiled lighting and 3-ray Hi-Z depth march at `res` (`t2` 2560x1600, `1080p`, `half`; default `t2`) for `steps` (4..64, default 16) iterations with four 1-channel `.x` depth samples per step, G-buffer reads, tiled light accumulation, and RGBA16F HDR output; `mode=chained` precedes the lighting pass with a tile-classifier compute pass separated by a pure-SSBO barrier (`mode=direct` skips classification). Per-slot outputs are poisoned and checked against a CPU reference | compact 1-channel texture destinations, dense-texture register cap / remat / loop spilling, pure-SSBO weak compute ordering (`mode=chained`), and fp16 HDR output (`mpix_s`) |
| `render.material` | Vulkan-only: one full-screen triangle at `res` (`1080p` or `256`; default `1080p`) with a large integer material shader: 320 constants every pixel needs, plus six features in ifs nested three deep with 84 chains of three dependent constant loads. More than a driver can load ahead of the draw, so it has to choose. `features=off` runs the same shader with every feature switched off (default `on`). `--verify` compares every pixel with the CPU | constant preloading in big material shaders, and what the choice costs when the features are off (`mpix_s`) |
| `render.gbuf_opaque` | 4-MRT (`A2B10G10R10_UNORM` x2, `R8G8B8A8_UNORM`, `R16G16_SFLOAT`) + `D32_SFLOAT` opaque PBR G-buffer at `res` (`t2`, `1080p`, `half`; default `1080p`), splitting `draws` (passes..1200, default 240) overlapping screen-aligned quads across `passes` (1..16, default 6) consecutive `LOAD_OP_LOAD` render passes. The fragment shader uses explicit 2D `textureGrad` masked `.rg`/`.r`/`.rgb` reads and a branch + post-branch repeated expression; RT2 and RT3 are verified against a CPU reference | banked 2D `LOD_GRAD` staging, compact masked texture dests, cross-branch repeated-expression hoisting, and multi-pass G-buffer pass-split cost (`mpix_s`, `us_per_pass`) |
| `render.depth_clear_load` | `passes` (1..12, default 6) compressed `fmt` (`d32f` or `d16`, default `d32f`) depth targets at `res` (`t2`, `1080p`, `2048`; default `2048`), each cleared to `1.0` and followed by a full-render-area depth-only `LOAD_OP_LOAD` pass drawing a top-left quadrant (`mode=same_cb` in one command buffer, `mode=multi_cb` across separate command buffers in one submission, or `mode=clear_op` baseline using `LOAD_OP_CLEAR`); final depth image is read back and checked against a CPU reference | tracked depth clear-value load elision (`z_load=0`) within and across command buffers (`us_per_pass`) |
| `render.disjoint_att_barriers` | `passes` (4..32, default 24) consecutive render passes onto disjoint `R8G8B8A8_UNORM` color attachments at `res` (`small` 256x128 or `half` 1280x800; default `small`) separated by `COLOR_ATTACHMENT_OUTPUT` barriers (`kind=disjoint`), plus `kind=disjoint_uab` (Vulkan-only: binds an unrelated `UPDATE_AFTER_BIND` sampled-image heap) and `kind=cdm_feed` (alternating compute SSBO producer + fragment consumer); targets are verified against a CPU reference | color-attachment barrier narrowing, bindless UAB WAR false-positive regression guard, render-start USC invalidate elision, and compute-to-fragment USC coherency (`us_per_pass`, `kpass_s`) |
| `desc.pool_churn` | Vulkan-only: resets a per-slot linear `VkDescriptorPool` (without `FREE_DESCRIPTOR_SET_BIT`), allocates `sets` (16..4096, default 512) 4-binding descriptor sets in chunks of `batch` (1, 8 or 16; default 1), updates every set, and dispatches a compute shader binding the final set; per-slot outputs are poisoned and checked word for word against a CPU reference | linear descriptor pool bump allocation, set freelist recycling, and descriptor update CPU overhead (`ns_per_set`, `record_cpu_us`) |

Workload patterns found by game-driven driver fixes run from their own plan, `suite/plan-games.txt`
(`compute.tile_reduce`, `compute.small_dispatches`, `rt.asupdate`, `rt.rayflags`, `rt.frame`, and the Cyberpunk 2077 compute,
render and RT chunks `games-cp2077-cs` / `games-cp2077-gfx` / `games-cp2077-rt`), so the full-record gate keeps its reference
rows: `tools/run-suite.sh --api vk --bin build/bin --out RECORD --plans suite/plan-games.txt`
(`--api mtl` on macOS).

The Direct3D and OpenGL default plans pair with Metal cases from `suite/plan-90pct.txt`,
`suite/plan-90pct-w2.txt` and `suite/plan-metal-refs.txt`, which adds the cases the other two do
not record. Capture the three in one run, so every case is recorded once:
`tools/run-macos.sh --plans "suite/plan-90pct.txt suite/plan-90pct-w2.txt suite/plan-metal-refs.txt"`.
The header of `suite/plan-metal-refs.txt` lists the Direct3D and OpenGL cases that have no Metal
workload, and the pairs that time different work (`compile.pso`, and Direct3D 12
`transfer.ops kind=mipchain`). `tools/compare.py` shows those pairs without a ratio.

The optional [GL/GLES executor](gl/README.md) covers the render and compute subset with the same sizes, warm-up, windows, and statistics. It also adds matched Vulkan `render.heavy kind=opaque` and `kind=texture` cases. See its documentation for supported modes and API comparison limits.

Present/swapchain is not covered yet (headless first).

## Depth

"Depth" is submission concurrency: how many submissions are in flight at
once. It is always the *total* number in flight, so every mode is comparable
at the same N.

- `mode=queue` (the default axis, N = 1, 2, 4, 8, 16, 32, 64): one queue, a
  ring of N slots. Vulkan: one `VkQueue`, N command pools/buffers, one
  timeline semaphore; submission k signals value k, and before submitting k
  the CPU waits for value k-N. Metal: one `MTLCommandQueue`; before committing
  command buffer k the CPU calls `waitUntilCompleted` on command buffer k-N.
- `mode=queues` (N = 2, 4, 8): N queues in one process, one thread per queue,
  each with 1 submission in flight. Vulkan: N `VkQueue`s of the family (hk
  gives each its own kernel queue and firmware context); Metal: N
  `MTLCommandQueue`s. Skipped when the device has fewer queues than N.
- `mode=procs` (N = 2, 4, 8, 16): N processes, each with one queue and 1
  submission in flight. Each process has its own DRM file, VM and firmware
  contexts. Children are started one at a time (each finishes its device setup
  and warm-up before the next starts), then all start the measured phase at
  the same instant.

Submissions are independent: no barriers or semaphores between them (Vulkan),
and every resource is created with untracked hazard tracking (Metal), so
neither driver adds dependencies the other does not.

Vulkan `render.postfx` shares its render targets across submissions. It orders
attachment writes before reusing those targets on the same queue. It skips
`mode=queues` with more than one queue.

Each submission is recorded fresh on both sides (Vulkan: reset the slot's
command pool, record, submit; Metal: new command buffer with unretained
references, encode, commit), because Metal has no reusable command buffers.

## Timing method (both executors)

Recorded standard Vulkan, GL and Metal runs request `--verify` by default.
`GB_VERIFY=0` runs diagnostic captures without the opt-in checks.
A timing with no passing recorded output check remains unverified.

With `--verify`, the classic Vulkan tests poison their output before each
pass and check it against a CPU reference after the pass drains, in every
mode. `mode=queues` gives each queue its own output; `mode=procs` children
send their checks to the parent, which combines them. ALU checks sample
lanes, the geometry check samples a covered pixel, and render.tvb allows
either colour within 1/8 pixel of a sliver edge; the other tests read their
full output. query, mem.buffer and mem.image check the drawn target, the
occlusion count, and an untimed allocate-use cycle. A mismatch fails the row
with `check.valid=false`. `submit.empty` has no output; its rows carry
`"check": {"exempt": true, "reason": "submissions have no output"}`.
The flag initializes copy and bandwidth inputs and orders reuse of shared
destinations, so use fresh matched baselines for comparisons. Runs with
existing per-test oracles continue to report those checks.

The GL classic suite poisons and checks the drained output of each pass in
the same way (`sync.finish` too); `compile.pso` rows are exempt.

The Metal flag checks the same classic cases against the same references
and CRCs, plus `render.tvb` and `diag.fill`. It overwrites each checked
output before every depth's stream and reads it after the stream drains.
Geometry and TVB rows check one covered pixel; Metal's bottom row is
Vulkan's top row. Light compute and render outputs use hazard-tracked
resources with this flag, so successive submits write in order.
`submit.empty` has no output and records `"check": {"exempt": true}`.

- **Warm-up:** `--warmup-ms` (default 300) of the same stream, discarded.
- **Runs:** `--runs` (default 5) consecutive windows of `--run-ms` (default
  250) each, measured on a continuous stream (no drain between windows).
  Completions are attributed to the window in which the CPU observes them.
- **Wall-clock metrics** (untimed pass: no timestamps at all):
  - `us_per_submit`: window length / completions in the window. The primary
    metric of every submission test. Its inverse is the submission rate.
  - `latency_us`: per submission, from just before `vkQueueSubmit`/`commit`
    to the moment the CPU wait for it returns. At depth 1 this is the round
    trip. At depth N it includes queueing (about N x `us_per_submit`).
  - `submit_cpu_us`: time inside `vkQueueSubmit` / `commit`.
  - `record_cpu_us`: time to record/encode the command buffer.
- **GPU metrics** (separate timed pass, `--timestamps on`, default on; 3
  windows): Vulkan writes a timestamp at the start and the end of each command
  buffer (host query reset, no in-stream reset commands); Metal reads
  `GPUStartTime`/`GPUEndTime` of each command buffer.
  - `gpu_us`: end - start per submission, where start is the later of the
    submission's own start stamp and the previous submission's end on the
    same queue. Clamp the result to zero if the whole interval overlaps.
    At depth >= 2, Metal command buffers can overlap and Vulkan can write
    a top-of-pipe stamp before earlier work finishes. This metric attributes
    the overlapping time only once.
  - `gpu_gap_us`: start of submission k - end of k-1 on the same queue (GPU
    idle between back-to-back submissions; meaningful at depth >= 2). A
    negative value means the start stamp was written before k-1 finished.
  - `us_per_submit_timed`: wall-clock rate during the timed pass. On hk
    timestamps ride on command retirement, so the difference from
    `us_per_submit` is itself a measured cost.
  - A test that records each submission as several command buffers
    (`render.pass_split mode=multi_cb`) writes the two stamps in command
    buffers of their own, submitted first and last in the same
    `vkQueueSubmit2`, so every recorded command buffer holds only the test's
    work.
- Percentiles: `median`, `p5` and `p95` are taken over the per-window values
  for rate metrics and over all individual samples for per-submission
  metrics; `n` is the number of values.
- All CPU times use the monotonic clock (`CLOCK_MONOTONIC` /
  `mach_absolute_time`).

## API equivalents and reading notes

- **Semaphores:** Vulkan timeline and binary semaphores have no exact Metal
  counterpart. `sync.signal` uses `MTLSharedEvent` for host signals and
  `MTLEvent` for queue-to-queue signals, for both `sema` values (the result
  carries `metal_sync`).
- **Timestamps:**
  - The `query kind=timestamp` test uses `vkCmdWriteTimestamp2` on Vulkan and
    stage-boundary counter sampling (`MTLCounterSampleBuffer`) on Metal.
  - The timed pass of every other test uses command-buffer start/end
    timestamps on Vulkan, and `GPUStartTime`/`GPUEndTime` on Metal.
  - Stock Mesa 26.2 hk on G14 does not bracket a compute dispatch with
    start/end timestamps (`gpu_us` stays around 24 us whatever the work);
    the tip tree does. Check that `gpu_us` tracks the work before trusting it.
- **Occlusion:** a non-precise occlusion query on Vulkan; the boolean
  visibility result mode on Metal.
- **Fills:** both backends write repeated `0x3f` bytes. Vulkan uses the
  32-bit pattern `0x3f3f3f3f` to match Metal's byte-valued `fillBuffer`.
- **Copies and fills:** both are driver-internal operations (hk uses meta
  compute kernels), so `copy.bw` measures the driver's selected implementation,
  including internal shader codegen.
- **Empty submissions:** `submit.empty` measures what the API does with an
  empty command buffer. hk completes it in userspace without a kernel job
  (about 1 us round trip on the host). Use `compute.light` for the cheapest
  submission that reaches the kernel and firmware.
- **Latency at depth N:** `latency_us` at depth N includes about N - 1
  queued submissions ahead of each one. Compare round-trip latency at depth 1,
  and throughput (`us_per_submit`) at depth.

## Layout

- `shaders/`: GLSL (compiled to SPIR-V at build time) and the MSL with the
  same algorithm. One file pair per shader.
- `vk/`: Vulkan executor `gpubench-vk` (C11, CMake, Vulkan loader + headers,
  glslang). Static libraries `gb_common` (CLI, stats, JSON, timing, child
  processes) and `gb_vk` (instance/device/queue, buffers, images, pipelines,
  the submission-stream engine) are exported for other lanes.
- `metal/`: Metal executor `gpubench-mtl` (Objective-C, one binary), built on
  a Mac with `tools/build-macos.sh`.
- `plan.txt`: the standard run plan (see below).
- `FAIRNESS.md`: compiled-code comparison per shader.

## Executor interface (common to `suite/` and `rt/`)

Every executor is a command-line binary. The Vulkan one is named
`gpubench-<lane>-vk` and the Metal one `gpubench-<lane>-mtl`, except the
standard suite's, which are `gpubench-vk` and `gpubench-mtl`.

```
<exe> --info                       print one JSON object: device and driver identity
<exe> --list                       print the test names, one per line
<exe> --test NAME [options]        run one test, print one result line per configuration
```

Options every executor accepts (unknown `--param` keys are an error):

| Option | Meaning |
| --- | --- |
| `--depths 1,2,4` | depth list; one result per depth (default: the test's own) |
| `--mode queue\|queues\|procs` | concurrency mode (default `queue`) |
| `--param key=value` | test parameter, repeatable (e.g. `kind=alu`, `res=1080p`) |
| `--warmup-ms N` | warm-up per configuration |
| `--runs N` | measured windows |
| `--run-ms N` | window length |
| `--timestamps on\|off` | run the timed pass |
| `--device N` | device index (Vulkan) |

Output: each configuration prints exactly one line on stdout that is a JSON
object with `"schema": "gpubench-result/1"` (see `records/SCHEMA.md`).
Anything else goes to stderr. A configuration the device cannot run prints a
result with `"status": "skip"` and a `"reason"`; a configuration that fails
prints `"status": "fail"` and an `"error"`. The exit status is non-zero only
when the executor could not run at all.

## Plans and the runner

`suite/plan.txt` (and `rt/plan.txt` when it exists) list one executor
invocation per line:

```
# chunk   lane    test            arguments
core-a    suite   compute.light   --depths 1,2,4,8,16,32,64
```

`lane` selects the executor (`suite` -> `gpubench-vk`/`gpubench-mtl`, `rt`
-> `gpubench-rt-vk`/`gpubench-rt-mtl`). `chunk` groups lines into runs of a
couple of minutes so that a locked GPU run on Neo stays short.
`tools/run-suite.sh` (used by `tools/run-linux.sh` and `tools/run-macos.sh`)
reads every plan, runs the selected chunks and writes one record directory.
It needs only a POSIX shell, so it runs on a stock macOS install.

## Building

Linux (Vulkan):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      [-DGB_VULKAN_INCLUDE=/path/to/Vulkan-Headers/include]
ninja -C build            # -> build/bin/gpubench-vk (and rt executors)
```

macOS (Metal), on a Mac with the command-line tools:

```
tools/build-macos.sh      # -> bin/macos/gpubench-mtl (and rt executors)
```

See `records/README.md` for running the suite and adding a record.
