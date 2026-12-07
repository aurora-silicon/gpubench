"""The Direct3D and OpenGL default plans pair with Metal cases of the same identity.

A Metal result pairs with a Linux result only when both have the same case identity:
lane, test, parameters, mode, tag, stamps and depth. suite/plan-90pct.txt and
suite/plan-90pct-w2.txt define most of those Metal cases; suite/plan-metal-refs.txt
adds the rest. These tests keep the three plans equal to the Direct3D and OpenGL cases,
minus the listed cases that have no Metal workload, and check that a matching key
also means the same parameters, run controls and executor defaults.
"""
import functools
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
REFS = "suite/plan-metal-refs.txt"
# The Direct3D and OpenGL plans and the APIs that run them.
LINUX_PLANS = {
    "d3d11": ["suite/plan-d3d.txt"],
    "d3d12": ["suite/plan-d3d.txt", "suite/plan-d3d12.txt"],
    "gl": ["suite/plan-gl-90pct.txt", "suite/plan-gl-90pct-w2.txt"],
}
# The standard Vulkan and Metal plan. Its pairings with Direct3D predate this reference
# plan and are not checked here.
STANDARD_PLANS = ["suite/plan.txt", "rt/plan.txt"]
# Metal-capable plans that already define cases the Linux plans pair with.
METAL_PLANS = ["suite/plan-90pct.txt", "suite/plan-90pct-w2.txt"]
DEFAULT_PLANS = STANDARD_PLANS + METAL_PLANS
# The documented Metal capture: one run of these plans records every reference once.
CAPTURE = METAL_PLANS + [REFS]
EXECUTORS = {
    "metal": ["suite/metal/main.m"],
    "d3d11": ["suite/d3d11/main.cpp"],
    "d3d12": ["suite/d3d12/main.cpp"],
    "gl": ["suite/gl/gl_wave1.c", "suite/gl/gl_wave2.c"],
}
RUN_CONTROLS = ("--warmup-ms", "--runs", "--run-ms", "--timed-runs", "--timestamps")

# Direct3D and OpenGL cases with no Metal case of the same workload: (test, parameters
# that select them). suite/plan-metal-refs.txt names the same cases in its header.
NO_METAL_WORKLOAD = [
    ("render.draws", {"mode": "direct"}),
    ("render.draws", {"mode": "instanced"}),
    ("render.draws", {"mode": "indirect"}),
    ("render.draws", {"mode": "mdi"}),
    ("render.heavy", {"kind": "opaque"}),
    ("render.heavy", {"kind": "fill", "msaa": "4"}),
    ("compute.image", {}),
    ("sync.finish", {}),
    ("render.deferred", {"mode": "split"}),
]

# Pairings with the same key that time different work: (API, test, parameters).
# Reviewed against the executor sources; tools/compare.py gives them no ratio.
NOT_COMPARABLE = {
    ("d3d11", "compile.pso", ()),
    ("d3d12", "compile.pso", ()),
    ("gl", "compile.pso", ()),
    ("d3d12", "transfer.ops", (("kind", "mipchain"),)),
}

# Parameters a paired case may leave out, with the default expression every executor
# that accepts the key reads it with. Reviewed by hand; the test reads the sources.
OMITTED_DEFAULTS = {
    ("render.shadow", "fmt"): '"d32f"',
    ("render.shadow", "inst"): "GB_SHADOW_DEFAULT_INST",
    ("render.deferred", "split"): "0",
    ("compile.pso", "salt"): "1",
}
# Keys an executor accepts for a test but never reads, so the value cannot change its work.
ACCEPTED_UNREAD = {
    ("d3d11", "compile.pso", "salt"),
    ("d3d12", "compile.pso", "salt"),
}


def plan_lines(path, root=ROOT):
    """(line number, lane, test, args) for every plan line."""
    lines = []
    for number, raw in enumerate((root / path).read_text().splitlines(), 1):
        fields = raw.split()
        if not fields or fields[0].startswith("#"):
            continue
        _chunk, lane, test, *args = fields
        lines.append((number, lane, test, args))
    return lines


def parse(path, root=ROOT):
    """Every (case, line, run controls, problems) of a plan.

    A case is (test, parameters, mode, tag, stamps, depth). A line without --depths
    records the executor's default depths; that is the same case on every executor,
    so it is kept as depth None.
    """
    out = []
    for number, lane, test, args in plan_lines(path, root):
        where = f"{path}:{number} {test}"
        params, depths, mode, tag, stamps, controls, problems = {}, [None], "queue", None, None, [], []
        it = iter(args)
        for arg in it:
            if arg == "--param":
                key, value = next(it).split("=", 1)
                if key in params:
                    problems.append(f"{where}: repeats --param {key}")
                params.setdefault(key, value)
            elif arg == "--depths":
                depths = [int(d) for d in next(it).split(",")]
            elif arg == "--mode":
                mode = next(it)
            elif arg == "--tag":
                tag = next(it)
            elif arg == "--stamps":
                stamps = next(it)
            elif arg in RUN_CONTROLS:
                controls.append(f"{arg} {next(it)}")
            elif arg != "--verify":
                problems.append(f"{where}: unexpected argument {arg}")
        for depth in depths:
            out.append(((test, frozenset(params.items()), mode, tag, stamps, depth), where, controls, problems))
    return out


def cases(path, root=ROOT):
    return {case for case, *_rest in parse(path, root)}


def cases_of(paths, root=ROOT):
    return set().union(*(cases(p, root) for p in paths))


def matches(case, test, want):
    return case[0] == test and all(dict(case[1]).get(k) == v for k, v in want.items())


def no_metal_workload(case):
    return any(matches(case, t, want) for t, want in NO_METAL_WORKLOAD)


@functools.lru_cache(maxsize=None)
def section(src, test):
    """The source sections whose header names the test (/* ---- 5. render.deferred ---- */)."""
    heads = list(re.finditer(r"^/\* *[-=]{3,}(.*)$", src, re.M))
    name = re.compile(rf"(?<![\w.]){re.escape(test)}(?![\w.])")
    return "".join(src[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(src)]
                   for i, h in enumerate(heads) if name.search(h.group(1)))


def metal_known_params(root=ROOT):
    """Test name -> accepted --param keys, read from the Metal executor's source."""
    return known_params((root / "suite" / "metal" / "main.m").read_text())


@functools.lru_cache(maxsize=None)
def known_params(src):
    arrays = {name: re.findall(r'"([^"]+)"', body) for name, body in
              re.findall(r"static const char \*const (\w+)\[\] = \{([^}]*)\};", src)}
    known = {}
    for test, arr in re.findall(r'\.name = "([^"]+)", \.known = (\w+)', src):
        known[test] = set(arrays[arr])
    for test, fn in re.findall(r'^\s*\{"([^"]+)", (\w+)\},$', src, re.M):
        if test in known:
            continue
        body = re.search(rf"^{fn}\(const struct gb_opts \*o\)\n\{{(.*?)^\}}", src, re.M | re.S)
        local = body and re.search(r"known\[\] = \{([^}]*)\}", body.group(1))
        known[test] = set(re.findall(r'"([^"]+)"', local.group(1))) if local else None
    return known


def accepted(api, test, root=ROOT):
    """The --param keys an executor accepts for a test."""
    if api == "metal":
        return metal_known_params(root).get(test)
    text = "".join(section((root / f).read_text(), test) for f in EXECUTORS[api])
    arrays = re.findall(r"known\[\] = \{([^}]*)\}", text)
    assert len(arrays) == 1, f"{api} {test}: expected one known[] array, found {len(arrays)}"
    return set(re.findall(r'"([^"]+)"', arrays[0]))


def reads(api, test, key, root=ROOT):
    """The default expressions an executor reads a key of a test with."""
    text = "".join(section((root / f).read_text(), test) for f in EXECUTORS[api])
    return re.findall(rf'gb_param\w*\(\s*\w+\s*,\s*"{re.escape(key)}"\s*,\s*([^)]*)\)', text)


def pairings(root=ROOT):
    """(API, case) for every Direct3D and OpenGL case that pairs with this reference set.

    Cases the standard plan also records, and cases with no Metal workload, are left out.
    """
    standard = cases_of(STANDARD_PLANS, root)
    return {(api, case) for api, plans in LINUX_PLANS.items() for case in cases_of(plans, root)
            if case not in standard and not no_metal_workload(case)}


def problems(root=ROOT):
    """Every way the reference set fails to give each paired case the same work."""
    found = []
    paired_plans = [REFS] + METAL_PLANS + [p for plans in LINUX_PLANS.values() for p in plans]
    for path in dict.fromkeys(paired_plans + STANDARD_PLANS):
        for _case, where, controls, line_problems in parse(path, root):
            found += line_problems
            if controls and path in paired_plans:
                found.append(f"{where}: run controls {' '.join(controls)} on a paired line")
    metal = cases_of(CAPTURE, root)
    known_by_api = {}
    for api, case in sorted(pairings(root), key=str):
        test, params = case[0], dict(case[1])
        if case not in metal:
            found.append(f"no Metal case for {api} {test} {params} depth {case[5]}")
        for executor in (api, "metal"):
            keys = known_by_api.setdefault((executor, test), accepted(executor, test, root))
            if keys is None:
                found.append(f"{executor} {test}: no accepted parameter list")
                continue
            for key in sorted(set(params) - keys):
                found.append(f"{executor} {test} does not accept {key}")
            for key in sorted(keys - set(params)):
                if (test, key) not in OMITTED_DEFAULTS:
                    found.append(f"{api} {test} {params} omits {key}; {executor} picks a default")
    for (test, key), default in OMITTED_DEFAULTS.items():
        for executor in EXECUTORS:
            keys = accepted(executor, test, root) if section_exists(executor, test, root) else None
            if not keys or key not in keys:
                continue
            seen = reads(executor, test, key, root)
            if (executor, test, key) in ACCEPTED_UNREAD:
                if seen:
                    found.append(f"{executor} {test} now reads {key} with {seen}; review its default")
            elif not seen or any(d.strip() != default for d in seen):
                found.append(f"{executor} {test} reads {key} with {seen or 'nothing'}, not {default}")
    defines = [p for p in (root / "suite").rglob("*") if p.is_file() and p.suffix in (".h", ".c", ".m", ".cpp")
               and re.search(r"#define GB_SHADOW_DEFAULT_INST\b", p.read_text(errors="replace"))]
    if len(defines) != 1:
        found.append(f"GB_SHADOW_DEFAULT_INST is defined in {len(defines)} files")
    return list(dict.fromkeys(found))


def section_exists(api, test, root=ROOT):
    if api == "metal":
        return test in metal_known_params(root)
    return any(section((root / f).read_text(), test) for f in EXECUTORS[api])


def test_reference_plan_adds_only_the_cases_the_other_plans_lack():
    linux = set().union(*(cases_of(plans) for plans in LINUX_PLANS.values()))
    expected = {c for c in linux - cases_of(DEFAULT_PLANS) if not no_metal_workload(c)}
    refs = cases(REFS)

    assert sorted(map(str, expected - refs)) == []
    assert sorted(map(str, refs - expected)) == []
    assert len(refs) == 5


def test_reference_plan_keeps_out_of_the_default_plans():
    assert cases(REFS) & cases_of(DEFAULT_PLANS) == set()


def test_combined_capture_records_each_case_once():
    seen = {}
    for path in CAPTURE:
        for case, *_rest in parse(path):
            seen.setdefault(case, []).append(path)
    assert {c: p for c, p in seen.items() if len(p) > 1} == {}


def test_documented_capture_command_runs_the_three_plans():
    command = 'tools/run-macos.sh --plans "' + " ".join(CAPTURE) + '"'
    assert command in (ROOT / REFS).read_text().replace("#   ", "")
    assert command in (ROOT / "suite" / "README.md").read_text().replace("\n", " ")


def test_pairing_counts():
    counts = {}
    for api, _case in pairings():
        counts[api] = counts.get(api, 0) + 1
    assert counts == {"d3d11": 22, "d3d12": 22, "gl": 31}
    new = {(api, case) for api, case in pairings() if case in cases(REFS)}
    assert len(new) == 10


def test_paired_cases_have_the_same_work():
    assert problems() == []


@pytest.mark.parametrize("test,want", NO_METAL_WORKLOAD)
def test_every_listed_exclusion_names_a_planned_case(test, want):
    linux = set().union(*(cases_of(plans) for plans in LINUX_PLANS.values()))
    assert any(matches(c, test, want) for c in linux)


def test_reference_plan_uses_metal_tests_and_parameters():
    known = metal_known_params()
    for _number, lane, test, args in plan_lines(REFS):
        assert lane == "suite", test
        assert test in known, f"gpubench-mtl has no {test}"
        keys = {args[i + 1].split("=", 1)[0] for i, a in enumerate(args) if a == "--param"}
        assert known[test] is not None and keys <= known[test], (test, keys, known[test])


def test_reference_plan_runs_the_metal_executor_with_output_checks(tmp_path, monkeypatch):
    monkeypatch.delenv("GB_VERIFY", raising=False)
    executor = tmp_path / "gpubench-mtl"
    executor.touch(mode=0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "tools" / "run-suite.sh"), "--api", "mtl", "--bin", str(tmp_path),
         "--out", str(tmp_path / "records"), "--plans", str(ROOT / REFS), "--dry-run"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    commands = result.stdout.splitlines()
    assert len(commands) == len(plan_lines(REFS))
    assert all(c.startswith(f"{executor} --test ") and c.endswith(" --verify") for c in commands)


# ---- not comparable pairings

def load_compare():
    spec = importlib.util.spec_from_file_location("gb_compare", ROOT / "tools" / "compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_not_comparable_pairings_are_planned():
    paired = pairings()
    for api, test, params in NOT_COMPARABLE:
        assert any(a == api and matches(c, test, dict(params)) for a, c in paired), (api, test)


def test_compare_marks_exactly_the_reviewed_pairings_not_comparable():
    compare = load_compare()
    marked = set()
    for api, case in pairings():
        key = ("suite", case[0], tuple(sorted(case[1])), case[2], case[5] or 1)
        if compare.not_comparable({api, "metal"}, key):
            marked.add((api, case))
        assert not compare.not_comparable({api, "vulkan"}, key)
        assert not compare.not_comparable({"metal"}, key)
    expected = {(api, c) for api, c in pairings()
                for a, test, params in NOT_COMPARABLE if a == api and matches(c, test, dict(params))}
    assert marked == expected
    # compile.pso: 2 Direct3D 11, 2 Direct3D 12 and 3 OpenGL; Direct3D 12 mipchain at depths 1 and 4.
    assert len(expected) == 9


def test_reference_plan_header_lists_the_not_comparable_pairings():
    header = (ROOT / REFS).read_text().split("not comparable", 1)[1].split("#\n", 1)[0]
    assert "compile.pso on Direct3D 11, Direct3D 12 and OpenGL" in header
    assert "transfer.ops kind=mipchain on Direct3D 12" in header


def write_record(path, api, rows):
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({"driver": {"api": api}}))
    lines = []
    for test, params, depth, median in rows:
        lines.append(json.dumps({
            "schema": "gpubench-result/1", "lane": "suite", "test": test, "params": params,
            "mode": "queue", "depth": depth, "status": "ok", "primary": "us",
            "metrics": {"us": {"unit": "us", "better": "lower", "median": median}},
        }))
    (path / "results.jsonl").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("api,mipchain", [("d3d12", False), ("d3d11", True)])
def test_compare_leaves_not_comparable_pairs_out_of_the_gaps(tmp_path, api, mipchain):
    rows = [("compile.pso", {"kind": "compute", "count": "32"}, 1, 1000.0),
            ("transfer.ops", {"kind": "mipchain"}, 4, 900.0),
            ("render.shadow", {"mode": "depth_only", "res": "2048"}, 1, 110.0)]
    write_record(tmp_path / "linux", api, rows)
    write_record(tmp_path / "macos", "metal", [(t, p, d, 100.0) for t, p, d, _m in rows])
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "compare.py"), str(tmp_path / "linux"),
                          str(tmp_path / "macos")], check=True, capture_output=True, text=True,
                         timeout=10).stdout
    gaps = out.split("## Biggest gaps", 1)[1].split("## Details", 1)[0]
    excluded = out.split("## Not comparable", 1)[1].split("## Biggest gaps", 1)[0]
    assert "| compile.pso | count=32,kind=compute | queue | - | n/c |" in out
    assert "compile.pso" not in gaps and "compile.pso count=32,kind=compute queue d1" in excluded
    assert "render.shadow" in gaps and "render.shadow" not in excluded
    assert ("transfer.ops" in gaps) == mipchain
    assert ("transfer.ops kind=mipchain queue d4" in excluded) != mipchain


def test_compare_keeps_vulkan_and_metal_compile_comparable(tmp_path):
    rows = [("compile.pso", {"kind": "compute", "count": "32"}, 1, 1000.0)]
    write_record(tmp_path / "linux", "vulkan", rows)
    write_record(tmp_path / "macos", "metal", [(t, p, d, 100.0) for t, p, d, _m in rows])
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "compare.py"), str(tmp_path / "linux"),
                          str(tmp_path / "macos")], check=True, capture_output=True, text=True,
                         timeout=10).stdout
    assert "## Not comparable" not in out
    assert "compile.pso" in out.split("## Biggest gaps", 1)[1]


def test_performance_gate_reference_holds_no_not_comparable_case():
    # tools/performance-gate.py counts wins only against this pinned macOS record.
    rows = [json.loads(line) for line in
            (ROOT / "records/neo/macos/20261023-25G83/results.jsonl").read_text().splitlines() if line.strip()]
    for _api, test, params in NOT_COMPARABLE:
        assert not any(r["test"] == test and all(r["params"].get(k) == v for k, v in params) for r in rows)


# ---- changes that keep the keys equal but change the work

@pytest.fixture
def tree(tmp_path):
    for path in [REFS] + DEFAULT_PLANS + [p for plans in LINUX_PLANS.values() for p in plans]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, tmp_path / path)
    shutil.copytree(ROOT / "suite", tmp_path / "suite", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.txt", "shaders"))
    assert problems(tmp_path) == []
    return tmp_path


def edit(root, path, old, new):
    text = (root / path).read_text()
    assert text.count(old) == 1, (path, old)
    (root / path).write_text(text.replace(old, new))


def test_n1_a_repeated_param_fails(tree):
    # The executor runs the first value; compare.py keys on the last.
    edit(tree, REFS, "--param kind=mipchain --depths 4", "--param kind=mipchain --param kind=clear_4m --depths 4")
    assert any("repeats --param kind" in p for p in problems(tree))


@pytest.mark.parametrize("controls", ["--runs 1 --run-ms 5", "--timestamps off"])
def test_n2_n3_run_controls_on_a_reference_line_fail(tree, controls):
    edit(tree, REFS, "--param kind=mipchain --depths 4", f"--param kind=mipchain --depths 4 {controls}")
    assert any("run controls" in p and REFS in p for p in problems(tree))


def test_n4_a_param_omitted_on_both_sides_fails(tree):
    # Direct3D defaults render.deferred to mode=dram and Metal to mode=tile.
    edit(tree, "suite/plan-d3d.txt", "--param mode=dram --param res=1080p --param msaa=1",
         "--param res=1080p --param msaa=1")
    edit(tree, "suite/plan-90pct.txt", "--param mode=dram --param res=1080p --param msaa=1",
         "--param res=1080p --param msaa=1")
    assert any("omits mode" in p for p in problems(tree))


def test_n5_a_changed_executor_default_fails(tree):
    edit(tree, "suite/metal/main.m", 'gb_param(o, "fmt", "d32f")', 'gb_param(o, "fmt", "d16")')
    assert any('metal render.shadow reads fmt' in p for p in problems(tree))
