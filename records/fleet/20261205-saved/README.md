# Saved Linux results on seven Macs and native Metal comparisons on five

These historical runs use GPUBench `ae90a40` and the installed Vulkan driver. The same physical Mac supplied both sides of each pair. Linux speed is relative to Metal. Each mean covers the positive matched medians for one Mac, with its pair count in parentheses.

| Mac | Linux date (UTC) | Linux ok / fail / unsupported / skipped | Metal ok / fail / unsupported / skipped | All | Compute | Render | Ray tracing | Ratios ≥1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| J413 | 2026-11-28 | 99 / 0 / 110 / 0 | 205 / 2 / 2 / 0 | 0.918× (95) | 0.886× (28) | 0.709× (41) | — | 25 / 95 |
| J473 | 2026-12-01 | 99 / 0 / 12 / 0 | No record | — | — | — | — | — |
| J615 | 2026-12-05 | 110 / 1 / 98 / 0 | 205 / 2 / 2 / 0 | 0.714× (109) | 0.651× (34) | 0.699× (43) | — | 29 / 109 |
| J713 | 2026-12-05 | 111 / 0 / 0 / 0 | No record | — | — | — | — | — |
| J616s | 2026-12-05 | 209 / 0 / 0 / 0 | 205 / 2 / 2 / 0 | 1.101× (202) | 0.929× (34) | 0.928× (44) | 1.152× (94) | 92 / 202 |
| J316s | 2026-11-28 | 99 / 0 / 110 / 0 | 205 / 2 / 2 / 0 | 0.842× (97) | 0.951× (28) | 0.662× (41) | — | 25 / 97 |
| Neo (J700) | 2026-11-28 | 209 / 0 / 0 / 0 | 207 / 0 / 2 / 0 | 1.093× (204) | 1.058× (34) | 1.003× (44) | 1.036× (96) | 94 / 204 |

All paired timings are unchecked. The suite predates the default output checks. Higher queue depths can reuse shared destinations. The table describes the recorded timing and cannot establish correctness or current performance. J615's 16-process triangle test failed. J473 and J713 have full standard Linux runs only. Neo uses the lab J700 reference.

## Largest shortfalls at depth one

For each Mac, the lowest compute or render speed ratio with a single submission in flight is shown. This avoids overlapping writes. The ray tracing column considers every matched depth. The unchecked bandwidth workload does not initialize its input data. Its timing may depend on the contents of the allocated memory.

| Mac | Single-queue compute or render | Vulkan / Metal (µs) | Speed | Slowest ray tracing case | Speed |
|---|---|---:|---:|---|---:|
| J413 | `render.heavy` fill 720p | 1033.1 / 463.0 | 0.448× | — | — |
| J615 | `compute.heavy` bw | 6756.8 / 1748.3 | 0.259× | — | — |
| J616s | `compute.light` | 108.3 / 89.0 | 0.822× | `rt.scene` medium sweep:blas at depth 2 (line 202) | 0.738× |
| J316s | `render.heavy` fill 1080p | 1634.0 / 526.3 | 0.322× | — | — |
| Neo (J700) | `render.heavy` fill 2160p | 2873.6 / 2747.3 | 0.956× | `rt.asbuild` tlas at depth 1 (line 137) | 0.723× |

## Comparison method

Each pair shares the device, suite revision, lane, workload, parameters, mode, depth, sweep tag, timestamp mode, output-check state and primary metric including its unit and direction. The run controls are warm-up milliseconds, runs and window milliseconds, or sample count for idle wake. Missing, failed, unsupported, excluded or incompatible rows have no ratio. A nonpositive query overhead has no ratio either. Query overhead is a difference between timings and can vary substantially near zero. The [accompanying TSV](pairs.tsv) retains the signed comparison outcome, source lines and status on both sides. A missing side means no exact identity match. For example, some unsupported cases omit parameters that the other API recorded.

Ratios divide Linux throughput by Metal throughput, or Metal time by Linux time. Each eligible identity contributes once to its geometric mean. The overall result also includes synchronization, copies, query overhead, idle wake, memory operations and empty submissions.

## Source records

GPUBench [suite revision](https://github.com/aurora-silicon/gpubench/tree/ae90a40f11b9ce22542fe55dabdb60033859fd13), [identity rules](https://github.com/aurora-silicon/gpubench/blob/6d96a97dc083d3c9c0f04d7937f88fccf52f4e43/tools/performance-gate.py) and [dashboard importer](https://github.com/aurora-silicon/gpubench/blob/bbdaa1ae412dc7ab2b46d36273efcee0dc398818/dashboard/import-record.py). The importer restores missing ray tracing tags and timestamp modes from the complete captured plan.

Standard plan SHA-256 `42997060989b8dbc577d546183216ed96b64d313bdd840c1adae2d9101ff1fe4`

Ray tracing plan SHA-256 `a96cb501b4c1ed6a8147279afb5c53f1c3f877276007fd4d1dcdfd6beccfc651`

| Mac | API | Captured (UTC) | Kernel or macOS build | Mesa | Results JSONL SHA-256 |
|---|---|---|---|---|---|
| J413 | vulkan | 2026-11-28T00:16:04Z | `7.3.0-aurora-fleet89` | be147e3 | `841eca99d237e3b5cf734f5038a3f028357227ef6caa8261f8b4d7640b70a9a0` |
| J413 | metal | 2026-11-23T10:00:43Z | `25G83` | — | `d5d6457ce8c942f935d037d43a2e11433319fb94057b86bef2776eb0fa4fea48` |
| J473 | vulkan | 2026-12-01T21:03:34Z | `7.3.0-aurora-m2combo30` | d4ad4a4 | `10b3d0686feb57714d8651b860e87561f6b80458a0ca838672749143ab8774e2` |
| J615 | vulkan | 2026-12-05T04:38:16Z | `7.3.0-1675a62307d2-47318133913.1-aurora-edge` | 36623c0 | `5237a20b15debc1636325b613e2147d25554cf08cc5bf52e6e634c46412a26e0` |
| J615 | metal | 2026-11-22T21:58:07Z | `26B123` | — | `5d43e07e5b9c2e8cd77814e61c64c09cee9ef0f8ede7a9a301513f68d2c52aed` |
| J713 | vulkan | 2026-12-05T04:59:26Z | `7.3.0-1675a62307d2-47318133913.1-aurora-edge` | d1c183b | `26e7b8027f19a067072220157515fae73dad8f85d04eaf382006b23d6cd15ba0` |
| J616s | vulkan | 2026-12-05T04:10:39Z | `7.3.0-1675a62307d2-47318133913.1-aurora-edge` | d4ad4a4 | `25810df4691862341afe29bbdd83487dd4c4ba401dafdc4881910816b01e4713` |
| J616s | metal | 2026-11-23T10:21:15Z | `26A428` | — | `fe4f2c44cbd3dd441dd5bf3783d18dede2287df55d2f16e74badb1687623d7bf` |
| J316s | vulkan | 2026-11-28T00:21:39Z | `7.3.0-aurora-fleet89` | be147e3 | `d141dfb949c97da47528af9163808f9eb833f50b52513289e9afd574a4aa4e28` |
| J316s | metal | 2026-11-23T09:18:20Z | `25C56` | — | `daaa8963517169e8ac16a1baa6e671cd1e7b0fc8c90d9fa7cccd09f5a6699d83` |
| Neo (J700) | vulkan | 2026-11-28T01:26:13Z | `7.3.0-aurora-fleet89` | d4ad4a4 | `a838cce531737b67a0c4cf65669d1115f95e7b50802d3bef687f4ab057d204dc` |
| Neo (J700) | metal | 2026-11-23T10:48:10Z | `25G83` | — | `60e370c8bc0bc76a57ef645eea002ca7912efe44740829a0b90ee6041fef01c1` |
