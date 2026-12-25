#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Compare the speed of two staged Mesa builds on one Mac. See perf-gate.md."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import signal
from statistics import median, stdev
import sys
import time

_spec = importlib.util.spec_from_file_location("batch_gate", Path(__file__).with_name("batch-gate.py"))
batch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(batch)

# (id, executor, test, depth, params). Every case reports one of METRICS.
CASES = [
    ("rt-frame-query", "rt-vk", "rt.frame", 1, ["kind=dynamic"]),
    ("rt-frame-pipeline", "rt-vk", "rt.frame", 1, ["kind=pipeline"]),
    ("rt-frame-materials", "rt-vk", "rt.frame", 1, ["kind=materials"]),
    ("rt-cull", "rt-vk", "rt.rayflags", 1, ["kind=opaque_cull_back"]),
    ("rt-first-hit", "rt-vk", "rt.rayflags", 1, ["kind=opaque_first_cull_back"]),
    ("rt-rays", "rt-vk", "rt.rays", 1, ["kind=incoherent"]),
    ("vk-postfx", "vk", "render.postfx", 1, ["res=1080p", "msaa=4"]),
    ("vk-gbuffer", "vk", "render.gbuf_opaque", 2, ["res=t2", "passes=6", "draws=240"]),
    ("vk-draws", "vk", "render.dx11_draws", 4, ["draws=4800"]),
    ("vk-bindless", "vk", "render.bindless_ubo", 1, ["mode=ubo_vec4", "draws=2048"]),
    ("vk-lighting", "vk", "compute.tiled_lighting", 1, ["res=t2", "steps=16", "mode=direct"]),
    ("vk-shadow", "vk", "render.shadow", 2, ["pos=matrix", "inst=16384", "res=2048"]),
    ("vk-material", "vk", "render.material", 2, ["features=on"]),
    ("vk-material-off", "vk", "render.material", 2, ["features=off"]),
    ("vk-fp16", "vk", "compute.fp16", 1, ["mode=gemv"]),
    ("vk-short-compute", "vk", "compute.light", 16, []),
    ("vk-short-render", "vk", "render.light", 16, ["kind=tri"]),
    ("vk-queue-sync", "vk", "sync.signal", 2, ["kind=queue", "sema=binary"]),
    ("gl-postfx", "gl", "render.postfx", 2, ["res=1080p", "msaa=1"]),
    ("gl-draws", "gl", "render.draws", 4, ["mode=direct", "draws=4096"]),
    ("gl-compute", "gl", "compute.image", 4, ["res=1080p"]),
]
METRICS = ("us_per_submit", "us_per_hop")  # A hop is one submission that waits for the other queue's semaphore.
ORDERS = ("ABBA", "BAAB")
WINDOW = dict(warmup_ms=300, runs=3, run_ms=300)
FLOOR = 0.03       # Changes below this never fail.
WIDEST = 0.10      # A wider noise band could hide a real slowdown.
REPEATS = 3        # Blocks measured again because another program used the GPU, per run.
SWITCH = 0.06      # Above this band, stray processes are the likely cause: try the medians.
EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}


def settings():
    """What each case runs. Its noise is only valid for exactly this."""
    return {name: [test, depth, *params] for name, _, test, depth, params in CASES}


class Skip(Exception):
    """The driver does not offer what the case needs."""


class Flaky(Exception):
    """The candidate failed, but not the same way twice in a row."""


def fast_cpus(root=Path("/sys/devices/system/cpu")):
    """The CPUs with the highest capacity (the P cores), or [] if unknown."""
    capacity = {int(p.parent.name[3:]): int(p.read_text()) for p in root.glob("cpu[0-9]*/cpu_capacity")}
    return sorted(cpu for cpu, c in capacity.items() if c == max(capacity.values()))


def machine_state():
    def read(path):
        try:
            return path.read_text().strip()
        except OSError:
            return None
    sys_ = Path("/sys")
    supplies = {p.name: {k: read(p / k) for k in ("type", "online", "status", "capacity") if (p / k).exists()}
                for p in sorted(sys_.glob("class/power_supply/*"))}
    temps = [int(t) / 1000 for t in map(read, sys_.glob("class/hwmon/hwmon*/temp*_input")) if t and t.isdigit()]
    return dict(governor=read(sys_ / "devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                power=supplies, hottest_c=max(temps, default=None), load=os.getloadavg()[0])


def measure(case, arm, exe, env, out, window=WINDOW):
    name, _, test, depth, params = case
    cmd = [str(exe), "--test", test, "--depths", str(depth), "--timestamps", "off"]
    for key, value in window.items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    for param in params:
        cmd += ["--param", param]
    try:
        result = batch.execute(cmd, env, out / "executors.log", timeout=60)
        record = json.loads(result.stdout)
    except batch.subprocess.TimeoutExpired as exc:
        raise batch.arm_error(arm, f"{arm} {name}: no result after 60 s") from exc
    except ValueError as exc:
        raise batch.arm_error(arm, f"{arm} {name}: no valid JSON (exit {result.returncode})") from exc
    with (out / "rows.jsonl").open("a") as f:
        print(json.dumps(dict(arm=arm, case=name, record=record)), file=f)
    if record.get("status") == "skip":
        raise Skip(record.get("reason") or record.get("error") or "not supported")
    if result.returncode or record.get("status") != "ok" or record.get("check", {}).get("valid") is False:
        raise batch.arm_error(arm, f"{arm} {name}: {record.get('error') or record.get('status')} "
                                   f"(exit {result.returncode})")
    metric = next(record["metrics"][m] for m in METRICS if m in record["metrics"])
    if (record["test"] != test or record["depth"] != depth or metric["unit"] != "us" or
            metric["n"] != window["runs"] or any(record[k] != v for k, v in window.items()) or
            not math.isfinite(metric["median"]) or metric["median"] <= 0):
        raise batch.Flag(f"{arm} {name}: unexpected benchmark record")
    return metric["median"]


def block_change(block):
    """Log ratio of candidate to base time in one ABBA or BAAB block. A linear drift cancels."""
    return sum(math.log(b) for b in block["B"]) / 2 - sum(math.log(a) for a in block["A"]) / 2


def median_change(blocks):
    """Log ratio of the median processes, and its band. A few stray processes move neither."""
    logs = {arm: [math.log(x) for b in blocks for x in b[arm]] for arm in "AB"}
    middle = {arm: median(v) for arm, v in logs.items()}
    # 1.4826 turns a median deviation into a standard deviation, 1.2533 is the price of a median over a mean.
    variance = sum((1.4826 * median(abs(x - middle[arm]) for x in v)) ** 2 / len(v) for arm, v in logs.items())
    return middle["B"] - middle["A"], max(FLOOR, 3 * 1.2533 * math.sqrt(variance))


def judge(blocks, noise=0.0):
    """Judge one case. `noise` is the Mac's calibrated standard deviation of a block's change.

    A few blocks can agree by chance, so the calibrated noise is a lower limit
    for the blocks' standard error. The band is three standard errors, at least FLOOR.

    On some Macs a whole process now and then runs at another speed. One of
    them spoils its block. So if the blocks show no change and their band is
    wide, the medians over all processes decide, if their band is narrower.
    That band comes from this run alone, without the calibrated noise.
    """
    changes = [block_change(b) for b in blocks]
    sigma = max(stdev(changes), noise)
    method, change, band = "blocks", median(changes), max(FLOOR, 3 * sigma / math.sqrt(len(changes)))
    if band > SWITCH and abs(change) <= band:
        middle, narrower = median_change(blocks)
        if narrower < band:
            method, change, band = "medians", middle, narrower
    if change > band:
        verdict = "SLOWER"
    elif change < -band:
        verdict = "FASTER"
    elif band > WIDEST:
        verdict = "NOISY"
    else:
        verdict = "SAME"
    # Averages that belong to the method, so that their ratio is close to the change.
    logs = {arm: [math.log(x) for b in blocks for x in b[arm]] for arm in "AB"}
    middle = median if method == "medians" else lambda v: sum(v) / len(v)
    samples = {arm: math.exp(middle(v)) for arm, v in logs.items()}
    return dict(verdict=verdict, base_us=samples["A"], head_us=samples["B"], change=math.expm1(change),
                band=band, method=method, sigma=sigma, blocks=[math.expm1(c) for c in changes])


class Run:
    def __init__(self, args, summary):
        self.out = args.out.resolve()
        self.envs = {arm: batch.environment(pair[1]) for arm, pair in (("A", args.base), ("B", args.candidate))}
        self.shas = dict(A=args.base[0], B=args.candidate[0])
        self.bins = {api: args.bin.resolve() / f"gpubench-{api}" for api in ("gl", "vk", "rt-vk")}
        self.summary = summary
        self.blocks, self.dropped = {}, {}
        self.candidate_silent = set()  # Cases without a number because of the candidate, never excused as noise.
        self.window = summary["window"] = dict(WINDOW, warmup_ms=args.warmup_ms)
        summary["executors_sha256"] = {api: batch.digest(exe) for api, exe in self.bins.items()}
        self.journal = batch.KernelJournal(summary["kernel_faults"])
        self.clients = batch.GpuClients(summary)

    def once(self, case, arm):
        self.clients.check(self.journal.last_arm, self.journal.last_step)
        with self.journal.observe(arm, case[0]):
            return measure(case, arm, self.bins[case[1]], self.envs[arm], self.out, self.window)

    def base(self, case):
        """One base process. Bad evidence, such as a window without a finished submission, is measured once more."""
        try:
            return self.once(case, "A")
        except batch.BudgetExpired:
            raise
        except batch.Flag as exc:
            self.summary.setdefault("retries", []).append(str(exc))
            return self.once(case, "A")

    def block(self, case, order):
        """Add one block, or drop the case with the reason. A block that another program disturbed is measured again."""
        while (block := self.one_block(case, order)) is not None:
            if not self.disturbed(case):
                self.blocks.setdefault(case[0], []).append(block)
                break

    def one_block(self, case, order):
        """One block, or None after dropping the case."""
        block = dict(A=[], B=[])
        try:
            for arm in order:
                block[arm].append(self.candidate(case) if arm == "B" else self.base(case))
        except Skip as exc:
            # A case that only the candidate skips has lost a feature.
            lost = arm == "B" and (block["A"] or self.blocks.get(case[0]) or not self.base_skips(case))
            self.dropped[case[0]] = ("BROKEN", f"the candidate skips it: {exc}") if lost else ("SKIP", str(exc))
        except batch.Regression as exc:
            self.dropped[case[0]] = ("BROKEN", str(exc))
        except Flaky as exc:
            self.dropped[case[0]] = ("FLAKY", str(exc))
        except batch.BudgetExpired:
            raise
        except batch.Flag as exc:
            self.dropped[case[0]] = ("NO DATA", str(exc))
            if arm == "B":
                self.candidate_silent.add(case[0])
        else:
            return block

    def disturbed(self, case):
        """Whether another program used the GPU during the block just measured and the block can be repeated.

        Only that use decides, never the block's result. The flag moves to the
        summary's `disturbed` list. Without a repeat left it stays a finding.
        """
        self.clients.check(self.journal.last_arm, self.journal.last_step)
        done = self.summary.setdefault("disturbed", [])
        if "used" not in self.clients.flagged or len(done) >= REPEATS:
            return False
        finding = next(f for f in self.summary["findings"] if f[1].startswith("other GPU clients used"))
        self.summary["findings"].remove(finding)
        self.clients.flagged.remove("used")
        done.append(dict(case=case[0], reason=finding[1]))
        return True

    def candidate(self, case):
        """One candidate process. A failure has to happen twice in a row to count, but a single one stays visible."""
        try:
            return self.once(case, "B")
        except batch.BudgetExpired:
            raise
        except (batch.Regression, batch.Flag) as exc:
            first = exc
        try:
            self.once(case, "B")
        except batch.BudgetExpired:
            raise
        except (batch.Regression, batch.Flag) as exc:
            if type(exc) is not type(first):
                raise Flaky(f"{first}, then {exc}") from exc
            self.still_works(case, exc)
            raise
        raise Flaky(str(first)) from first

    def still_works(self, case, failure):
        """A GPU that stopped for good fails every build. Only a base that still runs proves that the candidate is at fault."""
        try:
            self.once(case, "A")
        except batch.BudgetExpired:
            raise
        except Skip:
            pass
        except (batch.Regression, batch.Flag) as exc:
            raise batch.Flag(f"{failure}, but the base fails right after it too ({exc}): "
                             "restart this Mac and measure again") from failure

    def base_skips(self, case):
        try:
            self.base(case)
        except Skip:
            return True
        return False

    def identify(self):
        found = self.summary["identity"] = {}
        for arm in "AB":
            found[arm] = {api: batch.info(self.bins[api], api, self.envs[arm], self.shas[arm],
                                          self.out / "executors.log", arm) for api in ("gl", "vk")}
        if found["A"]["vk"]["device_name"] != found["B"]["vk"]["device_name"]:
            raise batch.Flag("the two builds report different GPUs")
        self.summary["gpu"] = found["A"]["vk"]["device_name"]

    def rounds(self, cases, count, start=0):
        for i in range(start, start + count):
            for case in cases:
                if case[0] not in self.dropped:
                    self.block(case, ORDERS[i % 2])


def gate(args, summary):
    cases = [c for c in CASES if not args.case or c[0] in args.case]
    run = Run(args, summary)
    results = summary["cases"] = {}
    summary["settings"] = settings()
    noise = {}
    known = json.loads(args.noise.read_text()).get(args.board) if args.noise else None
    if known:
        # A case that is newer than the file has no calibrated noise yet and is judged by its own spread.
        today = {name: s for name, s in settings().items() if name in known["settings"]}
        if (known["window"], known["settings"]) != (run.window, today):
            raise batch.Flag(f"the noise file was measured with another warm-up or other cases, calibrate {args.board} again")
        noise = known["noise"]
    # A case known to be this noisy on this Mac is judged when it can be, and doesn't spoil the run when it can't.
    unsteady = {name for name, sigma in noise.items() if 3 * sigma / math.sqrt(args.blocks) > WIDEST}

    def publish(case):
        name = case[0]
        if name in run.dropped:
            verdict, reason = run.dropped[name]
            if verdict == "NO DATA" and name in unsteady and name not in run.candidate_silent:
                verdict = "UNSTEADY"
            results[name] = dict(verdict=verdict, reason=reason)
        else:
            results[name] = judge(run.blocks[name], noise.get(name, 0.0))
            if results[name]["verdict"] == "NOISY" and name in unsteady:
                results[name]["verdict"] = "UNSTEADY"

    try:
        with run.journal.observe("A", "identity"):
            run.identify()
        run.rounds(cases, args.blocks)
        for case in cases:
            publish(case)
        # A slowdown has to show up again in fresh processes before it counts.
        suspects = [c for c in cases if results.get(c[0], {}).get("verdict") == "SLOWER"]
        first = {c[0]: (results[c[0]], run.blocks.pop(c[0])) for c in suspects}
        run.rounds(suspects, args.blocks, start=args.blocks)
        for case in suspects:
            publish(case)
            again = results[case[0]]
            result, blocks = first[case[0]]
            if again["verdict"] == "BROKEN":
                continue
            if "change" not in again:
                results[case[0]] = dict(result, verdict="UNREPEATED",
                                        reason=f"the repeat gave no result: {again['reason']}")
                continue
            both = judge(blocks + run.blocks[case[0]], noise.get(case[0], 0.0))
            results[case[0]] = dict(both, first_change=result["change"], second_change=again["change"],
                                    second_method=again["method"])
            # The medians of a noisy repeat don't clear a case that both rounds together still show as slower.
            cleared = again["method"] == "blocks" or both["verdict"] != "SLOWER"
            if again["verdict"] in ("SAME", "FASTER") and cleared:
                results[case[0]]["verdict"] = "UNCONFIRMED"
            elif again["verdict"] != "SLOWER":
                results[case[0]].update(verdict="UNREPEATED", reason="the repeat was too noisy to tell")
            elif both["verdict"] != "SLOWER":
                results[case[0]].update(verdict="UNREPEATED",
                                        reason="slower in both rounds, but not clearly over all processes")
    finally:
        run.journal.drain()
        run.clients.finish(run.journal.last_arm, run.journal.last_step)
    return overall(results, summary["findings"])


def overall(results, findings):
    """FAIL needs a confirmed slowdown on a quiet machine, or a candidate that breaks.

    PASS needs a clear answer from every case that the base supports.
    """
    verdicts = {r["verdict"] for r in results.values()}
    if "BROKEN" in verdicts or ("SLOWER" in verdicts and not findings):
        return "FAIL"
    clear = {"SAME", "FASTER", "UNCONFIRMED"}
    if findings or not verdicts & clear or verdicts - clear - {"SKIP", "UNSTEADY"}:
        return "INCONCLUSIVE"
    return "PASS"


def table(summary):
    """Markdown rows for one Mac."""
    def time_(us):
        return f"{us / 1000:.2f} ms" if us >= 1000 else f"{us:.1f} µs"
    words = dict(SLOWER="**slower**", FASTER="faster", SAME="same", UNCONFIRMED="same (first run not confirmed)",
                 NOISY="too noisy to tell", UNREPEATED="**slower, not confirmed**", BROKEN="**broken**",
                 FLAKY="**failed once**", SKIP="not supported", UNSTEADY="too noisy to tell, usual on this Mac")
    reason = lambda r: ": " + " ".join(r["reason"].replace("|", "/").split())[:160] if r.get("reason") else ""
    lines = ["| case | base | head | change in time | noise band | result |", "|---|--:|--:|--:|--:|---|"]
    for name, r in summary["cases"].items():
        if "change" in r:
            lines.append(f"| {name} | {time_(r['base_us'])} | {time_(r['head_us'])} | {r['change']:+.1%} | "
                         f"±{r['band']:.1%} | {words[r['verdict']]}{reason(r)} |")
        else:
            lines.append(f"| {name} | | | | | {words.get(r['verdict'], 'no data')}{reason(r)} |")
    text = "\n".join(lines) + "\n"
    if again := summary.get("disturbed"):
        text += f"\nMeasured again because another program used the GPU: {', '.join(d['case'] for d in again)}.\n"
    return text


def calibrate(paths):
    """Per-case noise from same-build runs: the standard deviation of a block's change, and what it was measured with."""
    blocks, windows = {}, {}
    for path in paths:
        summary = json.loads(path.read_text())
        if summary.get("settings") != settings():
            raise ValueError(f"{path}: measured with other cases than today's")
        if windows.setdefault(summary["board"], summary["window"]) != summary["window"]:
            raise ValueError(f"{path}: other warm-up or run length than the runs before it")
        if len(set(summary["requested_sha"].values())) != 1:
            raise ValueError(f"{path}: noise needs two copies of the same build")
        for name, r in summary["cases"].items():
            blocks.setdefault(summary["board"], {}).setdefault(name, []).extend(
                math.log1p(c) for c in r.get("blocks", []))
    # The true mean of a same-build change is zero, so a run's own offset counts as noise.
    return {board: dict(window=windows[board], settings=settings(),
                        noise={name: round(math.sqrt(sum(c * c for c in v) / len(v)), 4)
                               for name, v in sorted(cases.items()) if len(v) >= 4})
            for board, cases in sorted(blocks.items())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="measure base against candidate on this Mac")
    for option in ("--base", "--candidate"):
        r.add_argument(option, nargs=2, metavar=("MESA_SHA", "ENV_JSON"), required=True)
    r.add_argument("--bin", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True, help="new evidence directory")
    r.add_argument("--board", required=True, help="key of this Mac in the noise file, e.g. j700")
    r.add_argument("--noise", type=Path, help="noise file written by the calibrate command")
    r.add_argument("--blocks", type=int, default=4, help="blocks of four processes per case (default 4)")
    r.add_argument("--warmup-ms", type=int, default=WINDOW["warmup_ms"],
                   help=f"warm-up of each process (default {WINDOW['warmup_ms']})")
    r.add_argument("--case", action="append", choices=[c[0] for c in CASES], help="only this case (repeatable)")
    r.add_argument("--budget-s", type=int, default=1500)
    c = sub.add_parser("calibrate", help="print the noise file for same-build runs")
    c.add_argument("summaries", type=Path, nargs="+")
    t = sub.add_parser("table", help="print the table of a finished run")
    t.add_argument("summary", type=Path)
    args = p.parse_args()
    if args.command == "calibrate":
        print(json.dumps(calibrate(args.summaries), indent=2))
        return 0
    if args.command == "table":
        print(table(json.loads(args.summary.read_text())), end="")
        return 0
    if args.blocks < 2:
        p.error("--blocks must be at least 2")

    args.out.mkdir()
    cpus = fast_cpus()
    if cpus:
        os.sched_setaffinity(0, cpus)  # Inherited by every benchmark process.
    started = time.monotonic()
    summary = dict(schema="gpubench-perf-gate/1", board=args.board, kernel=platform.release(),
                   requested_sha=dict(A=args.base[0], B=args.candidate[0]), cpus=cpus, before=machine_state(),
                   cases={}, findings=[], kernel_faults=[])

    def deadline(signum, frame):
        raise batch.BudgetExpired(f"the gate hit its {args.budget_s} s budget")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.budget_s)
    try:
        verdict = gate(args, summary)
    except Exception as exc:
        verdict = "FAIL" if isinstance(exc, batch.Regression) else "INCONCLUSIVE"
        summary["findings"].append((verdict, str(exc) or type(exc).__name__))
    finally:
        signal.alarm(0)
    summary.update(verdict=verdict, after=machine_state(), elapsed_s=round(time.monotonic() - started, 1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{verdict} ({summary.get('gpu', 'unknown GPU')}, {summary['elapsed_s']} s)")
    print(table(summary), end="")
    for level, message in summary["findings"]:
        print(f"{level}: {message}")
    return EXIT[verdict]


if __name__ == "__main__":
    sys.exit(main())
