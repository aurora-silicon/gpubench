# SPDX-License-Identifier: GPL-2.0-only
"""The comparison scripts keep ray-tracing rows apart, and a failed row never hides a good one."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def scene(fps, **extra):
    return {"schema": "gpubench-result/1", "lane": "rt", "test": "rt.scene", "params": {"preset": "light"},
            "mode": "queue", "depth": 2, "status": "ok", "primary": "fps",
            "metrics": {"fps": {"unit": "fps", "better": "higher", "median": fps}}, **extra}


def run(tmp_path, a, b):
    for name, rows in (("a", a), ("b", b)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "compare.py"), str(tmp_path / "a"), str(tmp_path / "b")],
                         check=True, capture_output=True, text=True, timeout=10).stdout
    return out.split("## Summary", 1)[1].split("## Biggest gaps", 1)[0], out


FRAME = {"tag": "stamps-frame", "stamps": "frame"}


def test_repeated_rows_get_a_ratio_each(tmp_path):
    summary, _ = run(tmp_path, [scene(100), scene(90, **FRAME), scene(80, tag="sweep:moving")],
                     [scene(200), scene(90, **FRAME), scene(120, tag="sweep:moving")])
    assert "| rt:rt.scene | preset=light | queue | fps | **2.00** |" in summary
    assert "| rt:rt.scene [stamps-frame, stamps=frame] | preset=light | queue | fps | 1.00 |" in summary
    assert "| rt:rt.scene [sweep:moving] | preset=light | queue | fps | **1.50** |" in summary


def test_a_tagged_row_is_not_compared_with_an_untagged_one(tmp_path):
    summary, out = run(tmp_path, [scene(100), scene(50, **FRAME)], [scene(200)])
    assert "**2.00**" in summary and "**4.00**" not in summary
    assert "- only Linux: rt.scene [stamps-frame, stamps=frame] preset=light queue d2 (ok)" in out


def test_an_ok_row_counts_before_or_after_a_failed_one(tmp_path):
    failed = {**scene(0), "status": "fail", "error": "command buffer error"}
    for order in ([scene(200), failed], [failed, scene(200)]):
        (tmp_path / order[0]["status"]).mkdir()
        summary, out = run(tmp_path / order[0]["status"], [scene(100)], order)
        assert "| rt:rt.scene | preset=light | queue | fps | **2.00** |" in summary
        assert "- macOS: rt.scene preset=light queue d2 (fail: command buffer error)\n" in out


def test_the_last_of_two_ok_rows_counts(tmp_path):
    summary, out = run(tmp_path, [scene(100)], [scene(300), scene(200)])
    assert "| rt:rt.scene | preset=light | queue | fps | **2.00** |" in summary
    assert "- macOS: rt.scene preset=light queue d2 (ok)\n" in out


def test_repeated_crashes_are_counted(tmp_path):
    crash = {**scene(0), "params": {}, "depth": 0, "status": "fail", "error": "executor exited with code 139"}
    _, out = run(tmp_path, [crash] * 5, [scene(200)])
    assert "- only Linux: rt.scene - queue d0 (fail)\n" in out
    assert "- Linux: rt.scene - queue d0 (fail: executor exited with code 139), 4 times\n" in out


@pytest.mark.parametrize("script,args,want", [
    ("compare.py", ("{a}", "{b}", "--markdown"), "| rt.scene preset=light trace=query d2 | fps | 100 | 200 | 0.50 |"),
    ("report.py", ("--linux", "{a}", "--macos", "{b}"), "| light d2 | 100.0 / 200.0 |"),
])
def test_the_rt_scripts_count_the_ok_row_too(tmp_path, script, args, want):
    good = {**scene(200), "params": {"preset": "light", "trace": "query"}}
    failed = {**good, "status": "fail", "error": "command buffer error"}
    for name, rows in (("a", [{**good, "metrics": scene(100)["metrics"]}]), ("b", [failed, good]), ("c", [good, failed])):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    for macos in "bc":
        out = subprocess.run([sys.executable, str(ROOT / "rt" / "tools" / script),
                              *(x.format(a=tmp_path / "a", b=tmp_path / macos) for x in args)],
                             check=True, capture_output=True, text=True, timeout=10)
        assert want in out.stdout
        assert "repeated rows left out: 1" in out.stderr


@pytest.mark.parametrize("record", sorted(ROOT.glob("records/*/*/*/results.jsonl")),
                         ids=lambda p: "/".join(p.parts[-4:-1]))
def test_no_two_ok_rows_of_a_published_record_share_a_key(record):
    rows = [json.loads(line) for line in record.read_text().splitlines() if line.startswith("{")]
    spec = importlib.util.spec_from_file_location("gb_compare", ROOT / "tools" / "compare.py")
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    ok = [compare.key(r) for r in rows if r["status"] == "ok"]
    assert len(set(ok)) == len(ok)
