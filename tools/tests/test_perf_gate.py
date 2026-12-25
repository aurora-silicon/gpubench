# SPDX-License-Identifier: GPL-2.0-only
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess

import pytest

spec = importlib.util.spec_from_file_location("perf_gate", Path(__file__).parents[1] / "perf-gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def blocks(change, noise=0.002, count=4, drift=0.0, seed=1):
    """Synthetic blocks; `drift` is the shared slowdown per process."""
    rng, out, k = random.Random(seed), [], 0
    for i in range(count):
        block = dict(A=[], B=[])
        for arm in gate.ORDERS[i % 2]:
            slower = change if arm == "B" else 0
            block[arm].append(1000 * math.exp(rng.gauss(0, noise) + drift * k) * (1 + slower))
            k += 1
        out.append(block)
    return out


@pytest.mark.parametrize(("change", "expected"), [
    (0.0, "SAME"), (0.02, "SAME"), (0.05, "SLOWER"), (-0.05, "FASTER"), (-0.5, "FASTER")])
def test_verdict(change, expected):
    assert gate.judge(blocks(change))["verdict"] == expected


def test_shared_drift_cancels():
    result = gate.judge(blocks(0.0, noise=0.0, drift=0.02))
    assert result["change"] == pytest.approx(0, abs=1e-9)
    assert result["base_us"] == pytest.approx(result["head_us"])


def test_calibrated_noise_widens_the_band():
    quiet = blocks(0.05, noise=0.0)
    assert gate.judge(quiet)["verdict"] == "SLOWER"
    assert gate.judge(quiet, noise=0.0375)["verdict"] == "SAME"


def test_wide_band_still_reports_a_clear_change():
    # From a J700: the first block ran before the Mac was warm.
    wide = [dict(A=[1.0, 1.0], B=[r, r]) for r in (0.414, 0.482, 0.480, 0.481)]
    result = gate.judge(wide)
    assert result["band"] > gate.WIDEST and result["verdict"] == "FASTER"


def stray(change, strays):
    """Quiet blocks in which some processes, numbered from 0, ran at another speed. Seen with gl-postfx on M1 and M2."""
    out, k = blocks(change), 0
    for i, block in enumerate(out):
        for arm, slot in zip(gate.ORDERS[i % 2], (0, 0, 1, 1)):
            block[arm][slot] *= 0.72 if k in strays else 1
            k += 1
    return out


@pytest.mark.parametrize("strays", [{0}, {1, 6}, {0, 5, 10}])
@pytest.mark.parametrize(("change", "expected"), [(0.0, "SAME"), (0.08, "SLOWER"), (-0.08, "FASTER")])
def test_stray_processes_do_not_hide_the_answer(change, expected, strays):
    result = gate.judge(stray(change, strays), noise=0.1)
    assert (result["verdict"], result["method"]) == (expected, "medians")
    assert result["change"] == pytest.approx(change, abs=0.01)
    assert result["head_us"] / result["base_us"] == pytest.approx(1 + result["change"])


def test_medians_do_not_overrule_a_clear_slowdown():
    # Three of the eight candidate processes take twice as long. Their median alone would say nothing happened.
    partly = blocks(0.0)
    for block in partly[:3]:
        block["B"][0] *= 2
    assert gate.median_change(partly)[0] < gate.FLOOR
    result = gate.judge(partly)
    assert (result["verdict"], result["method"]) == ("SLOWER", "blocks")


def test_an_even_split_between_two_speeds_is_noisy():
    # Both base processes of the first and third block, both candidate processes of the others.
    assert gate.judge(stray(0.0, {0, 3, 4, 7, 8, 11, 12, 15}))["verdict"] == "NOISY"


@pytest.mark.parametrize(("verdicts", "findings", "expected"), [
    (["SAME", "FASTER", "SKIP"], [], "PASS"),
    (["SAME", "UNCONFIRMED"], [], "PASS"),
    (["SAME", "SLOWER"], [], "FAIL"),
    (["SAME", "SLOWER"], [("FLAG", "other GPU clients")], "INCONCLUSIVE"),
    (["SAME", "BROKEN"], [("FLAG", "other GPU clients")], "FAIL"),
    (["SAME", "SLOWER", "NO DATA"], [], "FAIL"),
    (["SAME", "NO DATA"], [], "INCONCLUSIVE"),
    (["SAME", "NOISY"], [], "INCONCLUSIVE"),
    (["SAME", "FLAKY"], [], "INCONCLUSIVE"),
    (["SAME", "UNREPEATED"], [], "INCONCLUSIVE"),
    (["SKIP"], [], "INCONCLUSIVE"),
    ([], [], "INCONCLUSIVE")])
def test_overall(verdicts, findings, expected):
    assert gate.overall({i: dict(verdict=v) for i, v in enumerate(verdicts)}, findings) == expected


class Journal:
    last_arm = last_step = None

    def __init__(self, evidence):
        pass

    def observe(self, arm, step):
        from contextlib import nullcontext
        return nullcontext()

    def drain(self):
        pass


class Clients:
    disturb = staticmethod(lambda n: False)  # Whether another program used the GPU before the n-th check.

    def __init__(self, summary):
        self.findings, self.flagged, self.n = summary["findings"], set(), 0

    def check(self, arm, step):
        self.n += 1
        if self.disturb(self.n) and "used" not in self.flagged:
            self.flagged.add("used")
            self.findings.append(("FLAG", f"other GPU clients used 66.0 ms of GPU time (check {self.n})"))

    finish = check


def noise_file(tmp_path, cases, warmup=300):
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(dict(j700=dict(window=dict(gate.WINDOW, warmup_ms=warmup), settings=gate.settings(),
                                              noise=cases))))
    return path


def run_gate(monkeypatch, tmp_path, time_of, blocks=4, noise=None, summary=None):
    """Run the gate with `time_of(case, arm, n)` as the benchmark; n counts that arm's processes."""
    monkeypatch.setattr(gate.batch, "KernelJournal", Journal)
    monkeypatch.setattr(gate.batch, "GpuClients", Clients)
    monkeypatch.setattr(gate.batch, "environment", lambda path: {})
    monkeypatch.setattr(gate.batch, "digest", lambda path: "0")
    monkeypatch.setattr(gate.Run, "identify", lambda self: None)
    seen = {}

    def measure(case, arm, exe, env, out, window):
        n = seen[case[0], arm] = seen.get((case[0], arm), 0) + 1
        return time_of(case[0], arm, n)

    monkeypatch.setattr(gate, "measure", measure)
    args = gate.argparse.Namespace(base=("a", ""), candidate=("b", ""), bin=tmp_path, out=tmp_path, board="j700",
                                   noise=noise, blocks=blocks, warmup_ms=300, case=["vk-draws", "rt-rays"])
    summary = {} if summary is None else summary
    summary.update(findings=[], kernel_faults=[])
    return gate.gate(args, summary), summary["cases"], seen


def test_slowdown_is_confirmed(monkeypatch, tmp_path):
    verdict, cases, seen = run_gate(monkeypatch, tmp_path,
                                    lambda case, arm, n: 110 if (case, arm) == ("vk-draws", "B") else 100)
    assert verdict == "FAIL"
    assert cases["vk-draws"]["verdict"] == "SLOWER" and cases["rt-rays"]["verdict"] == "SAME"
    assert seen["vk-draws", "B"] == 16 and seen["rt-rays", "B"] == 8  # Only the suspect ran again.


@pytest.mark.parametrize("check", [2, 5])  # Within the first block and at its end.
def test_a_disturbed_block_is_measured_again(check, monkeypatch, tmp_path):
    # The two candidate processes of the first block take twice as long, as they might next to another program.
    slow = lambda case, arm, n: 200 if (case, arm) == ("rt-rays", "B") and n <= 2 else 100
    monkeypatch.setattr(Clients, "disturb", staticmethod(lambda n: n == check))
    summary = {}
    verdict, cases, seen = run_gate(monkeypatch, tmp_path, slow, summary=summary)
    assert (verdict, summary["findings"]) == ("PASS", [])
    assert [d["case"] for d in summary["disturbed"]] == ["rt-rays"]
    assert cases["rt-rays"]["blocks"] == [0, 0, 0, 0] and seen["rt-rays", "B"] == 10
    assert "Measured again because another program used the GPU: rt-rays." in gate.table(summary)


def test_a_mac_that_is_never_quiet_stays_inconclusive(monkeypatch, tmp_path):
    monkeypatch.setattr(Clients, "disturb", staticmethod(lambda n: True))
    summary = {}
    slower = lambda case, arm, n: 120 if arm == "B" else 100
    assert run_gate(monkeypatch, tmp_path, slower, summary=summary)[0] == "INCONCLUSIVE"
    assert len(summary["disturbed"]) == gate.REPEATS and len(summary["findings"]) == 1


def test_a_slowdown_next_to_a_disturbed_block_still_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(Clients, "disturb", staticmethod(lambda n: n == 2))
    slower = lambda case, arm, n: 120 if (case, arm) == ("rt-rays", "B") else 100
    assert run_gate(monkeypatch, tmp_path, slower)[0] == "FAIL"


def test_a_crash_in_a_disturbed_block_still_counts(monkeypatch, tmp_path):
    def crash(case, arm, n):
        if (case, arm) == ("rt-rays", "B"):
            raise gate.batch.Regression("exited with status 1")
        return 100
    monkeypatch.setattr(Clients, "disturb", staticmethod(lambda n: n == 2))
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, crash)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("FAIL", "BROKEN")


def test_one_off_slowdown_does_not_fail(monkeypatch, tmp_path):
    verdict, cases, _ = run_gate(monkeypatch, tmp_path,
                                 lambda case, arm, n: 110 if (case, arm) == ("vk-draws", "B") and n <= 8 else 100)
    assert verdict == "PASS"
    assert cases["vk-draws"]["verdict"] == "UNCONFIRMED"


def test_broken_and_missing_cases(monkeypatch, tmp_path):
    def candidate_crash(case, arm, n):
        if (case, arm) == ("vk-draws", "B"):
            raise gate.batch.Regression("B vk-draws: exit 1")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, candidate_crash)
    assert (verdict, cases["vk-draws"]["verdict"]) == ("FAIL", "BROKEN")

    def flaky(case, arm, n):
        if (case, arm, n) == ("vk-draws", "B", 3):
            raise gate.batch.Regression("B vk-draws: exit 1")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, flaky)
    assert (verdict, cases["vk-draws"]["verdict"]) == ("INCONCLUSIVE", "FLAKY")
    assert "failed once" in gate.table(dict(cases=cases)) and "exit 1" in gate.table(dict(cases=cases))

    def unsupported(case, arm, n):
        if case == "rt-rays":
            raise gate.Skip("no ray tracing")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, unsupported)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("PASS", "SKIP")


@pytest.mark.parametrize("first", ["A", "B"])
def test_a_gpu_that_stopped_is_not_the_candidates_fault(first, monkeypatch, tmp_path):
    # From a J316s: the GPU stopped in one process, and every process after it found no device.
    dead = []

    def stops(case, arm, n):
        if dead or (case, arm, n) == ("vk-draws", first, 2):
            dead.append(arm)
            raise gate.batch.arm_error(arm, f"{arm} {case}: exit 2")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, stops)
    assert dead[0] == first
    assert (verdict, cases["vk-draws"]["verdict"]) == ("INCONCLUSIVE", "NO DATA")
    assert ("restart this Mac" in cases["vk-draws"]["reason"]) == (first == "B")


@pytest.mark.parametrize(("arm", "error", "verdicts"), [
    ("A", gate.batch.Flag, ("INCONCLUSIVE", "UNREPEATED")),
    ("B", gate.batch.Regression, ("FAIL", "BROKEN"))])
def test_slowdown_survives_a_failed_repeat(arm, error, verdicts, monkeypatch, tmp_path):
    def time_of(case, a, n):
        if (case, a) == ("rt-rays", arm) and n > 8:
            raise error("lost")
        return 130 if (case, a) == ("rt-rays", "B") else 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, time_of)
    assert (verdict, cases["rt-rays"]["verdict"]) == verdicts
    assert "lost" in gate.table(dict(cases=cases))
    if arm == "A":
        assert "+30.0%" in gate.table(dict(cases=cases))


def test_slowdown_survives_a_noisy_repeat(monkeypatch, tmp_path):
    def time_of(case, arm, n):
        if (case, arm) != ("rt-rays", "B"):
            return 100
        return 130 if n <= 8 else (100, 200)[(n - 1) // 2 % 2]  # Blocks disagree in the repeat.
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, time_of)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("INCONCLUSIVE", "UNREPEATED")
    assert "too noisy" in gate.table(dict(cases=cases))


def test_medians_of_the_repeat_do_not_clear_a_slowdown(monkeypatch, tmp_path):
    # Four of eight candidate processes at half speed in the first round, two in the repeat.
    def time_of(case, arm, n):
        return 200 if (case, arm) == ("rt-rays", "B") and n in {1, 3, 5, 7, 9, 13} else 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, time_of)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("INCONCLUSIVE", "UNREPEATED")
    assert (cases["rt-rays"]["method"], cases["rt-rays"]["second_method"]) == ("blocks", "medians")


def test_candidate_without_a_number_is_not_excused_as_noise(monkeypatch, tmp_path):
    noise = noise_file(tmp_path, {"rt-rays": 0.07, "vk-draws": 0.002})
    found = {}
    for silent in "AB":
        def time_of(case, arm, n):
            if (case, arm) == ("rt-rays", silent) and n in {3, 4}:
                raise gate.batch.Flag("empty window")
            return 100
        verdict, cases, _ = run_gate(monkeypatch, tmp_path, time_of, noise=noise)
        found[silent] = verdict, cases["rt-rays"]["verdict"]
    assert found == dict(A=("PASS", "UNSTEADY"), B=("INCONCLUSIVE", "NO DATA"))


@pytest.mark.parametrize(("arm", "bad", "expected"), [
    ("A", {3}, ("PASS", "SAME")),
    ("A", {3, 4}, ("INCONCLUSIVE", "NO DATA")),
    ("B", {3}, ("INCONCLUSIVE", "FLAKY")),  # The candidate must not lose evidence quietly.
    ("B", {1, 3, 5, 7}, ("INCONCLUSIVE", "FLAKY")),
    ("B", {3, 4}, ("INCONCLUSIVE", "NO DATA"))])
def test_unusable_numbers(arm, bad, expected, monkeypatch, tmp_path):
    def time_of(case, a, n):
        if (case, a) == ("rt-rays", arm) and n in bad:
            raise gate.batch.Flag(f"{a} rt-rays: unexpected benchmark record")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, time_of)
    assert (verdict, cases["rt-rays"]["verdict"]) == expected
    if expected[0] != "PASS":
        assert "unexpected benchmark record" in gate.table(dict(cases=cases))


@pytest.mark.parametrize("crash", [1, 2])
def test_two_different_failures_are_both_shown(crash, monkeypatch, tmp_path):
    def time_of(case, arm, n):
        if (case, arm) == ("rt-rays", "B") and n <= 2:
            raise gate.batch.Regression("exit 1") if n == crash else gate.batch.Flag("empty window")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, time_of)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("INCONCLUSIVE", "FLAKY")
    text = gate.table(dict(cases=cases))
    assert "empty window" in text and "exit 1" in text


def test_case_known_to_be_noisy_does_not_spoil_the_run(monkeypatch, tmp_path):
    """It is still timed: only a run without an answer is put down to the Mac."""
    def noisy(case, arm, n):  # In every block one of the builds runs at half speed, in turn.
        return 200 if (arm == "A") == ((n - 1) // 2 % 2 == 0) else 100

    def split(case, arm, n):
        return noisy(case, arm, n) if case == "rt-rays" else 100
    noise = noise_file(tmp_path, {"rt-rays": 0.07, "vk-draws": 0.06})
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, split, noise=noise)
    assert (verdict, cases["rt-rays"]["verdict"], cases["vk-draws"]["verdict"]) == ("PASS", "UNSTEADY", "SAME")
    assert "usual on this Mac" in gate.table(dict(cases=cases))
    assert run_gate(monkeypatch, tmp_path, split)[0] == "INCONCLUSIVE"  # Without the calibration it is a surprise.

    verdict, cases, _ = run_gate(monkeypatch, tmp_path, lambda case, arm, n: 100, noise=noise)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("PASS", "SAME")
    verdict, cases, _ = run_gate(
        monkeypatch, tmp_path, lambda case, arm, n: 120 if (case, arm) == ("rt-rays", "B") else 100, noise=noise)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("FAIL", "SLOWER")

    # No answer from any case is no answer.
    noise_file(tmp_path, {"rt-rays": 0.07, "vk-draws": 0.07})
    assert run_gate(monkeypatch, tmp_path, noisy, noise=noise)[0] == "INCONCLUSIVE"


def test_noise_from_another_warm_up_is_refused(monkeypatch, tmp_path):
    with pytest.raises(gate.batch.Flag, match="calibrate j700 again"):
        run_gate(monkeypatch, tmp_path, lambda case, arm, n: 100, noise=noise_file(tmp_path, {}, warmup=1500))


def test_noisy_case_still_has_to_work(monkeypatch, tmp_path):
    noise = noise_file(tmp_path, {"rt-rays": 0.07})

    def broken(case, arm, n):
        if (case, arm) == ("rt-rays", "B"):
            raise gate.batch.Regression("crashed")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, broken, noise=noise)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("FAIL", "BROKEN")

    def hiccup(case, arm, n):  # A window without a finished submission is part of being too noisy.
        if case == "rt-rays":
            raise gate.batch.Flag("no submission finished")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, hiccup, noise=noise)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("PASS", "UNSTEADY")


@pytest.mark.parametrize("skips", [1, 2])
def test_feature_only_the_candidate_lost(skips, monkeypatch, tmp_path):
    def lost(case, arm, n):
        if (case, arm) == ("rt-rays", "B"):
            raise gate.Skip("no ray tracing")
        return 100
    verdict, cases, _ = run_gate(monkeypatch, tmp_path, lost, blocks=skips + 1)
    assert (verdict, cases["rt-rays"]["verdict"]) == ("FAIL", "BROKEN")


def test_fast_cpus(tmp_path):
    for cpu, capacity in enumerate([1024, 426, 426, 1024]):
        (tmp_path / f"cpu{cpu}").mkdir()
        (tmp_path / f"cpu{cpu}/cpu_capacity").write_text(f"{capacity}\n")
    assert gate.fast_cpus(tmp_path) == [0, 3]
    assert gate.fast_cpus(tmp_path / "none") == []


def test_calibrate(tmp_path):
    def write(name, sha, values, warmup=300, settings=gate.settings()):
        path = tmp_path / name
        path.write_text(json.dumps(dict(board="j700", requested_sha=dict(A="a", B=sha),
                                        window=dict(gate.WINDOW, warmup_ms=warmup), settings=settings,
                                        cases={"vk-draws": dict(blocks=values), "rt-rays": dict(verdict="SKIP")})))
        return path
    same = write("same.json", "a", [0.01, -0.01, 0.01, -0.01])
    assert gate.calibrate([same])["j700"] == dict(window=gate.WINDOW, settings=gate.settings(),
                                                  noise={"vk-draws": pytest.approx(0.01, abs=1e-3)})
    with pytest.raises(ValueError):
        gate.calibrate([same, write("other.json", "b", [0.01] * 4)])
    with pytest.raises(ValueError, match="warm-up"):
        gate.calibrate([same, write("late.json", "a", [0.01] * 4, warmup=1500)])
    with pytest.raises(ValueError, match="other cases"):
        gate.calibrate([write("old.json", "a", [0.01] * 4, settings={})])


def test_noise_file_may_miss_new_cases_only(monkeypatch, tmp_path):
    path = noise_file(tmp_path, {"rt-rays": 0.07})
    noise = json.loads(path.read_text())
    settings = noise["j700"]["settings"]
    changed = settings.pop("vk-queue-sync")
    path.write_text(json.dumps(noise))
    assert run_gate(monkeypatch, tmp_path, lambda case, arm, n: 100, noise=path)[0] == "PASS"
    for name in ("vk-queue-sync", "removed-case"):
        path.write_text(json.dumps(dict(j700=dict(noise["j700"], settings={**settings, name: [*changed, "x=1"]}))))
        with pytest.raises(gate.batch.Flag, match="calibrate j700 again"):
            run_gate(monkeypatch, tmp_path, lambda case, arm, n: 100, noise=path)


def test_measure_reads_the_time_per_hop(tmp_path, monkeypatch):
    case = next(c for c in gate.CASES if c[0] == "vk-queue-sync")
    record = dict(test=case[2], depth=case[3], status="ok", check=dict(valid=True), **gate.WINDOW,
                  metrics=dict(us_per_hop=dict(unit="us", median=90.0, n=gate.WINDOW["runs"])))
    monkeypatch.setattr(gate.batch, "execute",
                        lambda *a, **k: subprocess.CompletedProcess([], 0, json.dumps(record)))
    assert gate.measure(case, "B", "exe", dict(os.environ), tmp_path) == 90.0


def test_measure_reads_the_record(tmp_path, monkeypatch):
    case = next(c for c in gate.CASES if c[0] == "rt-frame-query")
    record = dict(test=case[2], depth=case[3], status="ok", check=dict(valid=True), **gate.WINDOW,
                  metrics=dict(us_per_submit=dict(unit="us", median=17000.0, n=gate.WINDOW["runs"])))

    def respond(code=0, **changes):
        monkeypatch.setattr(gate.batch, "execute", lambda *a, **k: subprocess.CompletedProcess(
            [], code, json.dumps(dict(record, **changes))))
        return gate.measure(case, "B", "exe", dict(os.environ), tmp_path)

    assert respond() == 17000.0
    with pytest.raises(gate.batch.Regression):
        respond(check=dict(valid=False))
    with pytest.raises(gate.batch.Regression):
        respond(code=1, status="fail")
    with pytest.raises(gate.Skip):
        respond(status="skip", reason="no ray tracing")
    with pytest.raises(gate.batch.Flag):
        respond(depth=9)


def test_table_has_every_case():
    summary = dict(cases=dict(
        a=gate.judge([dict(A=[2000, 2000], B=[2200, 2200])] * 2), b=dict(verdict="SKIP", reason="x"), c=dict(verdict="NO DATA", reason="x")))
    text = gate.table(summary)
    assert "| a | 2.00 ms | 2.20 ms | +10.0% |" in text and "not supported" in text and "no data" in text


def test_shipped_noise_file_matches_todays_cases():
    """A changed or removed case makes every run refuse to start; recalibrate then. New cases may be missing."""
    noise = json.loads((Path(__file__).parents[1] / "perf-gate-noise.json").read_text())
    names = {c[0] for c in gate.CASES}
    for board, entry in noise.items():
        assert entry["settings"].items() <= gate.settings().items(), board
        assert set(entry["noise"]) <= names, board
        assert entry["window"]["runs"] == gate.WINDOW["runs"] and entry["window"]["run_ms"] == gate.WINDOW["run_ms"], board
