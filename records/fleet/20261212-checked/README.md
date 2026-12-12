# Checked Vulkan runs on saved Aurora kernels, 12 December 2026

The standard runs use [GPUBench 6d96a97](https://github.com/aurora-silicon/gpubench/commit/6d96a97dc083d3c9c0f04d7937f88fccf52f4e43), the installed Borealis driver and the saved boot entry. No driver overrides, trial kernels or clock settings were used. The process ran silently. Each row below comes from the archived JSONL for that run. The dashboard feed contains its medians, check states and full SHA-256.

Verification initializes inputs and orders reuse of outputs. An unchecked Metal result is not a comparable reference for a verified Vulkan case. For machines with older paired results, choose the checked Linux run in Run Records. The [earlier matched comparisons](../20261205-saved/) remain available. Short PR controls have no effect on default scores.

## Standard plan

| Machine | Kernel commit | Mesa | Verified | Exempt | Skipped | Failed | UTC | JSONL SHA-256 prefix |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| J413 | `38bfb6b2bd37` | `07d1abe` | 92 | 7 | 12 | 0 | 03:25:01 | `32a77d3ccb54` |
| J473 | `a83e69cc592b` | `07d1abe` | 92 | 7 | 12 | 0 | 03:31:24 | `d266cab80f30` |
| J316s | `8b06c2bae9f9` | `07d1abe` | 92 | 7 | 12 | 0 | 03:37:31 | `60f1a95b559a` |

The seven exempt submissions have no output. The twelve queue-related skips on a single-queue device require multiple queues. J473 and J713 still need native Metal records from those same machines.

J616s ran the full standard and RT plans. Its console log recorded 111 standard passes and 97 of 98 RT passes. The 4,096-object scene failed the [CPU comparison in #77](https://github.com/aurora-silicon/gpubench/issues/77). Target staging was already gone at final collection. The full-length timings are unavailable. The five earlier J616s controls below were archived separately.

## Short comparisons and candidate workloads

The main and [#73](https://github.com/aurora-silicon/gpubench/pull/73) standard controls used the same plan, 60 ms warm-up and three 80 ms windows. The game and descriptor tests cover #73 and its [readback correction](https://github.com/aurora-silicon/gpubench/pull/75). A USB hub error during the J413 game run interrupted the harness after all 32 game rows were written. The remaining cases resumed on the same boot. No GPU fault was reported.

The first [deferred lighting](https://github.com/aurora-silicon/gpubench/pull/74) and [split rendering](https://github.com/aurora-silicon/gpubench/pull/76) controls used earlier revisions. Only compare rows with the stated revision and controls. The invalid 7×8 and 8×7 extents are intended skips.

| Machine | Run | Revision | Verified | Exempt | Skipped | Failed | UTC | JSONL SHA-256 prefix |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| J413 | bounds | `efa221d` | 1 | 0 | 2 | 0 | 03:30:26 | `cfb99caaee85` |
| J413 | deferred | `7a52d06` | 8 | 0 | 0 | 0 | 03:24:28 | `a109f42bf0ef` |
| J413 | fixed-games | `81c5fb3` | 32 | 0 | 0 | 0 | 03:29:48 | `b8d256b0c6fd` |
| J413 | fixed-pool | `81c5fb3` | 6 | 0 | 0 | 0 | 03:30:22 | `3df2703573ce` |
| J413 | games | `3fb9dca` | 32 | 0 | 0 | 0 | 03:22:07 | `74ae14dada24` |
| J413 | main-std | `6d96a97` | 92 | 7 | 12 | 0 | 03:19:37 | `f353d08f40f3` |
| J413 | pool | `3fb9dca` | 6 | 0 | 0 | 0 | 03:24:13 | `a24da49f35bd` |
| J413 | pr73-std | `3fb9dca` | 92 | 7 | 12 | 0 | 03:20:52 | `974073455c35` |
| J413 | split | `efa221d` | 28 | 0 | 1 | 0 | 03:30:27 | `908d140f4a3c` |
| J316s | fixed-games | `81c5fb3` | 32 | 0 | 0 | 0 | 03:36:54 | `d013e91ad27b` |
| J316s | fixed-pool | `81c5fb3` | 6 | 0 | 0 | 0 | 03:37:27 | `2d5a55f8ab0a` |
| J616s | deferred | `7a52d06` | 8 | 0 | 0 | 0 | 03:03:01 | `8364af261945` |
| J616s | games | `3fb9dca` | 32 | 0 | 0 | 0 | 03:01:25 | `19e7f6a215c6` |
| J616s | main-std | `6d96a97` | 104 | 7 | 0 | 0 | 02:59:01 | `1e0a7c56ec10` |
| J616s | pool | `3fb9dca` | 6 | 0 | 0 | 0 | 03:02:46 | `bbdb7794cf5f` |
| J616s | pr73-std | `3fb9dca` | 104 | 7 | 0 | 0 | 03:00:13 | `5d52e7ffe8c2` |
