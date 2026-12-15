# J473 (Mac mini M2, G14G) default-install GPU benchmarks, 15 December 2026

These runs capture the saved Fedora 45 Aurora Edge boot on the lab Mac mini M2 (`J473`, `Apple M2 (G14G B0)`) using [GPUBench 5c8be3c](https://github.com/aurora-silicon/gpubench/commit/5c8be3c) with output checks enabled (`GB_VERIFY=1`) and no kernel, boot, Mesa, or driver overrides (other than selecting the GL driver backend for `gl-native` vs `gl-zink`).

## Exact build IDs

| Component | Exact identifier |
| --- | --- |
| Device / GPU | Mac mini M2 (`J473`), `Apple M2 (G14G B0)` |
| OS | Aurora Fedora Remix 45 (`SELinux=Enforcing`, `balanced` profile, default `ulimit -l = 8192` KiB) |
| Kernel | `7.3.0-735485e60c8c-49092825627.1-aurora-edge` |
| `aurora.ko` GNU build ID | `baedaff7dcb5a9ad81cabf0e84261d9bdf5ee4e2` |
| GPU firmware | `27.2` (`0x141170181119`) |
| Stage 2 SHA-256 | `b3ab5cec7eedad52af23b7226482147fc6bc08e3b172e540dfd95737a17f28dc` |
| Mesa | `mesa-aurora-{dri,vulkan}-drivers-26.3.0-46.fc45.aurora.aarch64`, `mesa-aurora-libOpenCL-26.3.0-46.fc45.aurora.aarch64` (`git-e186063e44`) |
| Vulkan loader / Borealis | `vulkan-loader-1.4.363.0-1.fc45.aarch64`, Borealis `1.4.363` (`driver_version 0x6802063`) |
| GPUBench suite | `5c8be3c` |

## GPUBench records (`GB_VERIFY=1`)

| Run ID | Plans | Verified | Exempt | Unchecked | Skipped | Failed | Results SHA-256 prefix |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `j473/vulkan/2026-12-15T06:32:18Z` | `suite/plan.txt` | 92 | 7 | 0 | 12 | 0 | `e3d65fafbc64` |
| `j473/vulkan/2026-12-15T06:29:50Z` | `suite/plan-games.txt` | 44 | 0 | 0 | 0 | 0 | `22b1c22337cc` |
| `j473/gl-native/2026-12-15T06:36:49Z` | `plan-gl-90pct` + `w2` (`aurora`) | 22 | 3 | 18 | 0 | 0 | `d345d8539639` |
| `j473/gl-zink/2026-12-15T06:37:54Z` | `plan-gl-90pct` + `w2` (`zink`) | 22 | 3 | 18 | 0 | 0 | `0dcae682dc4d` |

The 12 Vulkan skips require multiple queues on this single-queue device. All 44 game representative rows (`compute.tile_reduce`, `compute.small_dispatches`, `rt.asupdate`, `compute.volumetric_fog`, `compute.tiled_lighting`, `render.gbuf_opaque`, `render.depth_clear_load`) passed output checks with zero GPU faults.

## Companion default-install benchmarks (same boot)

| Benchmark | Mode | Outcome | GPU faults |
| --- | --- | --- | ---: |
| `vkmark` | 1920x1080 headless, default Vulkan discovery | Score **3537** | 0 |
| `glmark2-gbm` (native) | 1920x1080 offscreen, default `aurora` GL, 33 scenes | Score **3587** | 0 |
| `glmark2-gbm` (Zink) | 1920x1080 offscreen, `zink` over Borealis, 33 scenes | Score **964** | 0 |
| Geekbench 6.7.1 OpenCL | Default env (Rusticl, zero overrides) | 8/8 PASS ([7016879](https://browser.geekbench.com/v6/compute/7016879)) | 0 |
| Geekbench 6.7.1 Vulkan | Default env (Borealis, zero `prlimit`, zero overrides, incl. Background Blur) | 8/8 PASS ([7016880](https://browser.geekbench.com/v6/compute/7016880)) | 0 |
| `gpubench-stress-vk` | `--all --duration 60 --kernel-log` | 13 pass, 1 fail (`compute.long` `ETIMEDOUT` at `0.48 s`, recovered in `1 ms`), 3 skip (`xq.*`) | 1 (recovered) |

## Remaining gaps

- **Same-machine macOS Metal reference**: J473 still lacks a same-machine macOS 27.2 Metal reference record (pending the hypervisor lane), so these Linux rows remain unscored against Metal until that baseline is captured.
- **`gpubench-stress-vk` `compute.long`**: Calibration trips the G14 27.2 firmware compute watchdog (`ETIMEDOUT` at `g14_v27_2.rs:814`, `FAULT_INFO=0x0`, `slot 0`) at `0.48 s`; per-client recovery restores the GPU in `1 ms` and all 10 remaining stress tests pass.
