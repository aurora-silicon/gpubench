# gpubench

Vulkan, Metal, and GL/GLES benchmarks for GPU driver development. The standard suite measures submission, scheduling, synchronization, memory management, and GPU execution. The ray-tracing extension adds procedural scenes, acceleration-structure builds, and ray-query workloads. The stress suite checks driver robustness with pass/fail tests.

The Vulkan and Metal executors use matching workloads, dimensions, queue depths, warm-up periods, and timing windows. Untimed throughput and GPU-timestamp measurements are separate passes. See [the timing method](suite/README.md) and [comparison limits](suite/FAIRNESS.md).

## Published records

| Device | OS | Configurations | Status | Coverage |
| --- | --- | ---: | --- | --- |
| [Neo / A18 Pro](records/neo/macos/20261023-25G83/) | macOS 26.6.2 (25G83) | 209 | 207 passed, 2 unsupported | 111 standard, 98 ray tracing |
| [M5 Pro](records/m5-pro/macos/20261023-26B5086k/) | macOS 27.2 (26B5086k) | 82 | 82 passed | Standard core, heavy work, concurrency, and driver features |

The Neo skips are Vulkan-only ray-tracing pipeline modes. M5 Pro ray-tracing, memory-allocation, and tiler-overflow sweeps were not run in this record. Results cover different test sets; compare matching configurations.

[Record documentation](records/README.md) lists the records of the other Macs and all Linux records, and describes provenance, coverage, thermal data, and historical source revisions. Raw measurement values are retained unchanged.

## Build and run

One command builds what is missing and records every API the machine can run, with output checks on:

```sh
tools/bench.sh --device my-device
```

On Linux that is Vulkan (with the ray-tracing plan), native GL, GL through Zink, and Direct3D 11/12 when their executors are built; `--apis vk,gl` picks a subset. On macOS it builds and runs the Metal executors. Each API writes one record under `records/<device>/`, and `records/last-bench.txt` lists them. Copy `records/` to a checkout of the `gpu-dashboard` branch and run `dashboard/publish.sh records/last-bench.txt` to put the runs on gpu.aurorasilicon.org. Arguments after `--` go to `run-linux.sh` or `run-macos.sh`, for example `-- --chunks core-a`.

### Optional result upload

Nothing is uploaded automatically. To share benchmark results with Aurora Silicon's telemetry collector (`https://telemetry.aurorasilicon.org`), pass `--upload` to `bench.sh` or run `tools/upload.py` after inspecting the local record:

```sh
# Build, run, and prompt to upload sanitized results at the end
tools/bench.sh --device my-device --upload

# Or inspect first, then upload the last run
tools/upload.py --last --dry-run
tools/upload.py --last
```

`tools/upload.py` strips hostnames and local home paths from `meta.json`, compresses the JSON payload with gzip, and prompts for confirmation unless `--yes` is passed. Pass `--summary-only` to share metadata and pass/skip/fail totals without individual result rows.

The steps it runs are below.

### macOS

Requires an arm64 Mac and Xcode command-line tools.

```sh
tools/build-macos.sh bin/macos
tools/run-macos.sh --device my-device --chunks core-a,core-b,multi,feat
```

### Linux

Requires CMake, Ninja, a C11 compiler, the Vulkan loader, and `glslangValidator`. The included Vulkan headers are a fallback when system headers are unavailable.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
tools/run-linux.sh --device my-device --chunks core-a,core-b,multi,feat
```

The build also produces `build/bin/gpubench-stress-vk`, the stress suite: pass/fail driver stress tests that check every result and can run on a desktop in about five minutes (`gpubench-stress-vk --kernel-log`). See [stress/](stress/README.md).

Set `VK_DRIVER_FILES` to select a specific driver. The Linux runner accepts `--lock FILE` to coordinate GPU use with other jobs. Use `--chunks core-a` for the submission tests, or omit `--chunks` for the complete standard and ray-tracing plans.

Set `GB_COOLDOWN_CMD` to a script to run before each chunk, for example one that waits for the GPU to cool. It gets the record directory and the chunk name as arguments. It is skipped after a chunk that recorded no ok rows, such as ray-tracing chunks on a driver without ray tracing.

For a short functional run, set `GB_WARMUP_MS=20 GB_RUNS=1 GB_RUN_MS=40 GB_TIMED_RUNS=1`. Keep those results separate from measured runs.

The optional [GL/GLES executor](suite/gl/README.md) runs matched render and compute workloads through headless EGL. Build with `-DGB_BUILD_GL=ON`; use `MESA_LOADER_DRIVER_OVERRIDE=aurora` or `zink` to select the Mesa GL driver. `tools/run-linux.sh --api gl` writes a GL record from the two GL plans, and `--api d3d11` or `--api d3d12` a Direct3D record from `suite/plan-d3d.txt` (see [suite/d3d11](suite/d3d11/README.md)).

## Layout

- [suite/](suite/README.md): standard compute, render, synchronization, and memory benchmarks.
- [rt/](rt/README.md): ray-tracing scenes and microbenchmarks.
- [stress/](stress/README.md): driver stress tests with pass/fail verdicts (Linux, Vulkan).
- [records/](records/README.md): per-device records and JSON schema.
- [probe/tgmocc/](probe/tgmocc/README.md): threadgroup-memory occupancy probe, with the measured per-core capacity.
- `tools/`: portable builders, runners, and record comparison. `tools/performance-gate.py` is the strict full-record gate: a Linux record passes only when every comparable row beats the pinned macOS reference of the same device, Neo by default ([details](tools/performance-gate.md)).

## License

Project code is licensed under [GNU GPL version 2 only](LICENSE), identified as `GPL-2.0-only`. Vendored Vulkan headers retain their upstream licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
