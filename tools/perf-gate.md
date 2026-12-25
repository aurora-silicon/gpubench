# Mesa performance gate

`perf-gate.py` tells whether a Mesa change makes a Mac slower. It runs 21 short cases with two staged Mesa builds, the PR's merge base and its head, on the same boot, and compares the time per submission.

```sh
python3 tools/perf-gate.py run --base "$BASE_SHA" base.json --candidate "$HEAD_SHA" head.json \
  --bin build/bin --board j700 --noise tools/perf-gate-noise.json --out run1
```

`base.json` and `head.json` hold the environment of each staged build, as described in [fleet-gate.md](fleet-gate.md#kit-and-staging). A run takes about 6 minutes, or 12 with `--warmup-ms 1500`. A slowdown adds a repeat of the cases concerned.

| exit | verdict | meaning |
|--:|---|---|
| 0 | PASS | every case the base supports gave a clear answer, and none is a confirmed slowdown |
| 1 | FAIL | a confirmed slowdown, or a case that works on the base and breaks on the head |
| 2 | INCONCLUSIVE | the machine was not quiet, or a case has no clear answer: no data, too noisy, one failure that did not repeat, or a slowdown that could not be repeated. The table gives the reason. Run it again. |

`run1/summary.json` holds the numbers, `run1/rows.jsonl` every benchmark record. `perf-gate.py table run1/summary.json` prints the Markdown table.

## Cases

Ray tracing (six cases), Vulkan render and compute (twelve) and OpenGL (three), listed at the top of `perf-gate.py`. `vk-draws` and `gl-draws` keep several submissions in flight and are limited by the driver's CPU work; the rest are limited by the GPU. `vk-short-compute` and `vk-short-render` queue 16 tiny jobs, so they show the cost of starting and finishing a job. `vk-queue-sync` passes tiny jobs back and forth between two queues, and each one waits for the other queue's semaphore; it needs a driver with two queues. `vk-shadow`, `vk-material`, `vk-material-off` and `rt-frame-materials` are there for the shader compiler: position matrices, a large fragment shader with its features on and off, and several hit shaders. A case the base does not support is left out. A case that only the head skips counts as broken.

## How it decides

- **Same conditions.** Base and head processes alternate in blocks of four, `ABBA` then `BAAB`, so a Mac that warms up slows both equally. All cases run once per round, which spreads each case over the whole run. Every process is pinned to the P cores.
- **Noise band.** Each block gives one base-to-head change. The band is three standard errors of those changes, and at least 3 %. The standard error uses the spread in this run or the Mac's calibrated noise, whichever is larger.
- **Stray processes.** On M1 and M2 a whole process now and then runs at another speed, with either build, and spoils its block. If the blocks show no change and their band is above 6 %, the gate compares the median process of each build instead, with a band from the spread around those medians, and uses that if its band is narrower. `method` in `summary.json` says which one gave the answer. The medians ignore up to three slow processes of eight, so a change that makes a build slow only some of the time can count as noise.
- **Confirmation.** A slowdown beyond the band is measured again with fresh processes. It fails the gate only if the repeat and both rounds together are also beyond the band. The repeat clears it only if its blocks say so, or if both rounds together no longer show it; otherwise the run is inconclusive. A crash or a wrong result fails the gate if it happens twice in a row and the base still runs right after it. If the base fails too, the GPU has stopped, and the run is inconclusive. A single crash or wrong result makes the run inconclusive, and the table shows it.
- **Quiet machine.** If another process uses more than 1 % of the GPU during a block, the block is thrown away and measured again, whatever its result, at most three times per run. The table names the case and `summary.json` lists it under `disturbed`. After that a slowdown does not fail the PR and the run is inconclusive. A GPU fault in the kernel log counts as a failure of the case it happened in.
- **Unusable numbers**, such as a window in which no submission finished. A base process runs once more, and `summary.json` lists it under `retries`. In the build under test, even one makes the run inconclusive, and the table shows it. These checks and the build identity check come from [batch-gate.py](batch-gate.md).

## Noise per Mac

Run the gate with two copies of the same build in two directories, at least twice, and turn the results into the noise file:

```sh
python3 tools/perf-gate.py calibrate aa1/summary.json aa2/summary.json > tools/perf-gate-noise.json
```

- **M1 and M2 Macs need `--warmup-ms 1500`**, for these runs and for every other run. Their GPU slows down about half a second into a render load, by up to 40 %, and the default 300 ms warm-up measures across that step.
- **Cases known to be noisy on a Mac do not hold up a run.** These are the cases whose calibrated noise alone gives a band above 10 %. They are timed like the others, and a slowdown or a break in them fails the gate. Only if there is no answer does the table say so and the run still passes.
- **Calibrate again after a change to a case or a warm-up.** The file stores what it was measured with. `calibrate` and `run` refuse a mismatch. A new case is the exception: `run` judges it by the spread of its own run until the Mac is calibrated again.

The file covers only the boards you pass, so pass the runs of every board. The shipped file covers the M1 Pro (J316s), both M2s (J413, J473), the M3 (J615), the M4 (J713), the M4 Pro (J616s) and the M5 Pro (K114s), from runs on 2026-12-22 and 2026-12-23. Boards without an entry use the spread of their own run only, which judges fewer cases as too noisy. A same-build run that ends in FAIL is a false alarm. Count those before making the gate required anywhere.
