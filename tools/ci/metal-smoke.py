#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Run every Metal suite case once at depth 1 with --verify.

Also exercise overlapping command buffers with render.heavy at depth 16.
Fails when a case crashes, fails to build its shaders, or reports a failed
output check. A case the runner's GPU cannot run may skip."""
import json
import subprocess
import sys

exe = sys.argv[1]
tests = subprocess.run([exe, "--list"], capture_output=True, text=True, check=True).stdout.split()
probe = subprocess.run([exe, "--test", tests[0], "--verify", "--depths", "1", "--runs", "1", "--run-ms", "1"],
                       capture_output=True, text=True, timeout=600)
verify = ["--verify"] if "unknown argument --verify" not in probe.stderr else []
if not verify:
    print("this executor has no --verify; running without output checks")
bad = []
for test in tests:
    depths = "1,16" if test == "render.heavy" else "1"
    cmd = [exe, "--test", test, *verify, "--depths", depths, "--runs", "1", "--run-ms", "500", "--warmup-ms", "100"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rows = []
    for line in p.stdout.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    for r in rows:
        check = r.get("check") or {}
        print(f"{test} {r.get('params')} {r.get('status')} check={check} {r.get('reason', '')}")
        if test == "render.heavy" and r.get("status") == "ok":
            times = {k: r["metrics"][k]["median"] for k in ("gpu_us", "gpu_gap_us", "us_per_submit_timed")
                     if k in r["metrics"]}
            print(f"  depth={r['depth']} {times}")
        if check.get("valid") is False:
            bad.append(f"{test}: output check failed")
        elif r.get("status") == "fail":
            print("  " + json.dumps(r)[:1500])
            bad.append(f"{test}: {r.get('error') or r.get('reason') or 'failed'}")
    if p.returncode != 0 and not rows:
        bad.append(f"{test}: exit {p.returncode}")
    if p.returncode != 0 or not rows or any(r.get("status") == "fail" for r in rows):
        print("  " + p.stderr[-1500:].replace("\n", "\n  "))
import os
rt = os.path.join(os.path.dirname(exe), "gpubench-rt-mtl")
if os.path.exists(rt):
    # Short ray-tracing lines; rt.scene records its output check on every row.
    for args in (["rt.scene", "--param", "preset=light"], ["rt.scene", "--param", "preset=medium"],
                 ["rt.scene", "--param", "preset=light", "--stamps", "frame"],
                 ["rt.scene", "--param", "preset=medium", "--stamps", "frame"],
                 ["rt.asbuild", "--param", "kind=blas", "--param", "tris=65536"]):
        p = subprocess.run([rt, "--test", *args, "--warmup-ms", "200", "--runs", "1", "--run-ms", "500"],
                           capture_output=True, text=True, timeout=600)
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        for r in rows:
            check = r.get("check") or {}
            print(f"rt {' '.join(args)} {r.get('status')} check={check} {r.get('error', '')}")
            if check.get("valid") is False:
                bad.append(f"rt {args[0]}: output check failed")
            elif r.get("status") == "fail":
                bad.append(f"rt {' '.join(args)}: {r.get('error', 'failed')}")
            elif "--stamps" in args and r.get("status") == "ok":
                metrics = r.get("metrics", {})
                splits = {"gpu_update_us", "gpu_as_us", "gpu_raster_us", "gpu_rt_us", "gpu_composite_us"}
                if (r.get("stamps") != "frame" or not check.get("valid")
                        or metrics.get("gpu_us", {}).get("median", 0) <= 0 or splits.intersection(metrics)):
                    bad.append(f"rt {' '.join(args)}: expected checked frame timing without pass splits")
        if not rows:
            print("  " + p.stderr[-1500:].replace("\n", "\n  "))
            bad.append(f"rt {args[0]}: exit {p.returncode}")
print(f"{len(tests)} cases")
if bad:
    print("FAILED:\n  " + "\n  ".join(bad))
    sys.exit(1)
