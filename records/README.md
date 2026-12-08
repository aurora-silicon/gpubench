# Benchmark records

Each record contains `meta.json` and `results.jsonl`, following [SCHEMA.md](SCHEMA.md). A result identifies the workload, parameters, concurrency mode, depth, run controls, status, and metrics. The primary statistic is the median across measurement windows where applicable. Unsupported configurations remain in the record with a reason.

## macOS records

- [Neo, macOS 26.6.2 / 25G83](neo/macos/20261023-25G83/): 111 standard configurations and 98 ray-tracing configurations. Two RT pipeline configurations are unsupported by the Metal executor. The power/thermal trace spans the full combined run.
- [M5 Pro, macOS 27.2 / 26B5086k](m5-pro/macos/20261023-26B5086k/): 82 standard configurations from `core-a`, `core-b`, `multi`, and `feat`. No RT sweep was performed. Privileged power sampling was unavailable; the metadata retains the available thermal state and records that limitation.
- [M1 Max (MacBook Pro 16-inch 2021, J316c), macOS 27.2 / 26B123](m1-max/macos/20261205-26B123/): 82 standard configurations from `core-a`, `core-b`, `multi`, and `feat` with `--verify`; the Metal executor skips the 20 `multi` rows under verification, so [`-c`](m1-max/macos/20261205-26B123-c/) supplies `multi` without the output check, [`-b`](m1-max/macos/20261205-26B123-b/) repeats the four chunks, and [`-d`](m1-max/macos/20261205-26B123-d/) is the `rt-scene-a` probe (software ray queries; M1 has no RT pipeline). Unprivileged run, no powermetrics trace; Energy Mode Automatic, charger connected.
- [M4 Max (MacBook Pro 16-inch 2024, 40-core GPU, J616c), macOS 27.2.1 / 26B131](m4-max/macos/20261206-26B131/): 111 standard configurations and 98 ray-tracing configurations with `--verify` (185 ok, 22 skip, 2 fail: the 20 `multi` rows skip under verification, 2 RT pipeline rows are Vulkan-only, and the 2 `rt.scene` `stamps-frame` rows hit Metal command buffer errors on `26B131`); [`-b`](m4-max/macos/20261206-26B131-b/) supplies the 20 `multi` rows without `--verify` (20 ok), and [`-c`](m4-max/macos/20261206-26B131-c/) is the 82-configuration standard reference (`core-a`, `core-b`, `multi`, `feat` with `--verify`: 62 ok, 20 skip) pinned in `tools/performance-gate.py`. Unprivileged runs, no powermetrics trace; Energy Mode Automatic, charger connected.

These are macOS measurements.

## Linux records

- [Neo, Aurora Fedora Remix 44 / kernel 7.3.0-neo.final, Mesa aurora-wip 81dbbce](neo/linux/20261113-7.3.0-neo.final-81dbbce/): the 18 `rt.scene` chunks of `rt/plan.txt` (61 configurations) at suite `8679dd1`, the Vulkan executor with per-resource frame-start dependencies. Mesa is a private build selected through the ICD environment, not the system Mesa. The metadata replaces the hostname with the device label and the runner's absolute paths with build names; `results.jsonl` is byte-identical to the run's output.
- [M1 Max (J316c), Aurora Fedora Remix 44 / kernel 7.3.0-53.fc44.aurora, Mesa aurora 932669a](m1-max/linux/20261205-7.3.0-53.fc44.aurora.aarch64-932669a/): the same four chunks with `--verify` (70 ok, 12 `queues` rows skipped: the Vulkan device exposes one queue), balanced power profile, before linux#4509 and linux#4582; [`-b`](m1-max/linux/20261205-7.3.0-53.fc44.aurora.aarch64-932669a-b/) repeats it. Same machine and suite revision as the M1 Max macOS records above.
- [M1 Max (J316c), Aurora Fedora Remix 44 / kernel 7.3.0-57.fc44.aurora, Mesa aurora-wip 73256d5](m1-max/linux/20261208-7.3.0-57.fc44.aurora.aarch64-73256d5-b/): the same four chunks with `--verify` at suite `ccd294c` (70 ok, 12 `queues` rows skipped), on the first kernel that carries linux#4509 and linux#4582 and a Mesa that carries mesa#1714; balanced power profile, internal panel only with the desktop session locked (lock screen; during `-c` the panel was powered off by DPMS in the last chunk); [`-c`](m1-max/linux/20261208-7.3.0-57.fc44.aurora.aarch64-73256d5-c/) repeats it with the charger connected throughout (`-b` started on a full battery and the charger was connected during the run). The [unsuffixed record](m1-max/linux/20261208-7.3.0-57.fc44.aurora.aarch64-73256d5/) was taken first with two external 2560x1440 displays active on a Thunderbolt dock; the dock emitted display events during the run and the runner's health filter flagged display-controller firmware lines after the last chunk (`health.stopped`, no GPU driver lines), so the two internal-display records are the ones to compare. Same machine and suite revision as the 7.3.0-53 and macOS records above.

## Provenance

The measurements predate this public repository. [SOURCES.json](SOURCES.json) records the development revisions and original source-file hashes. Standard-suite algorithms are taken from revision `311a5e6`; the RT implementation is taken from `01efdc2`, the source revision recorded for the Neo run. The change from Neo's standard revision `3a13953` to `311a5e6` moves the `metal_sync` label outside the metrics object; it does not change the measured workload.

Publication adds licensing, portable build/runner cleanup, and documentation. Hostnames are replaced with device labels. Raw `results.jsonl` values are byte-identical to the retained originals; original metadata hashes and published record hashes are in SOURCES.json. Historical records may contain the `metal_sync` string inside `metrics`; comparison tools handle this representation. The `gpu_family` field reports a supported Metal family, not necessarily the highest family supported by the device.

## Comparing records

```sh
python3 tools/compare.py RECORD_A RECORD_B --labels A,B --out comparison.md
```

Only matching `(lane, test, parameters, mode, depth)` configurations join. Do not treat a missing configuration as zero. Differences in hardware, OS version, clocks, thermal state, and compiler output must be considered before attributing a gap to a driver path. GPU timestamp passes can change scheduling and throughput; use the untimed primary metric for submission throughput and inspect timed results separately.
