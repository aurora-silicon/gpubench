import json
import os
import subprocess
from pathlib import Path

import pytest


TOOLS = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("runner", ["run-linux.sh", "run-macos.sh"])
@pytest.mark.parametrize("value", ["", " \t\n "])
def test_record_runner_rejects_an_empty_plan_list(tmp_path, runner, value):
    record_root = tmp_path / "records"
    result = subprocess.run(
        [
            "bash", str(TOOLS / runner), "--plans", value,
            "--out-root", str(record_root), "--bin", str(tmp_path / "missing"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 2
    assert "--plans requires at least one plan" in result.stderr
    assert not record_root.exists()


@pytest.mark.parametrize("runner", ["run-linux.sh", "run-macos.sh"])
def test_record_runner_leaves_caller_globs_literal(tmp_path, runner):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "plan.txt").touch()
    record_root = tmp_path / "records"
    result = subprocess.run(
        [
            "bash", str(TOOLS / runner), "--plans", "suite/plan*.txt",
            "--out-root", str(record_root), "--bin", str(tmp_path / "missing"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 2
    assert "suite/plan*.txt" in result.stderr
    assert not record_root.exists()


def test_suite_runner_can_use_a_literal_plan_with_metacharacters(tmp_path, monkeypatch):
    plan = tmp_path / "plan[1].txt"
    plan.write_text("quick suite literal\n")
    (tmp_path / "plan1.txt").write_text("quick suite wildcard\n")
    executor = tmp_path / "gpubench-vk"
    executor.touch(mode=0o755)
    monkeypatch.delenv("GB_VERIFY", raising=False)

    result = subprocess.run(
        [
            "bash", str(TOOLS / "run-suite.sh"), "--api", "vk", "--bin", str(tmp_path),
            "--out", str(tmp_path / "records"), "--plans", str(plan), "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    assert result.stdout.strip() == f"{executor} --test literal --verify"


@pytest.mark.parametrize("api,lane,setting,flag", [
    ("vk", "suite", None, " --verify"),
    ("gl", "suite", None, " --verify"),
    ("gl", "gl", None, " --verify"),
    ("vk", "rt", None, ""),
    ("mtl", "suite", None, " --verify"),
    ("gl", "suite", "0", ""),
    ("mtl", "suite", "0", ""),
])
def test_recorded_suite_output_verification_defaults(tmp_path, monkeypatch, api, lane, setting, flag):
    if setting is None:
        monkeypatch.delenv("GB_VERIFY", raising=False)
    else:
        monkeypatch.setenv("GB_VERIFY", setting)
    plan = tmp_path/"plan.txt"
    plan.write_text(f"quick {lane} output-case\n")
    name = f"gpubench-{api}" if lane in ("suite", api) else f"gpubench-{lane}-{api}"
    executable = tmp_path/name
    executable.touch(mode=0o755)
    result = subprocess.run(
        ["bash", str(TOOLS/"run-suite.sh"), "--api", api, "--bin", str(tmp_path),
         "--out", str(tmp_path/"records"), "--plans", str(plan), "--dry-run"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    assert result.stdout.strip() == f"{executable} --test output-case{flag}"


def test_suite_runner_preserves_executor_failures(tmp_path):
    plan = tmp_path / "plan.txt"
    plan.write_text(
        "quick suite early\nquick suite reported\nquick suite interrupted\nquick suite next\n"
    )
    executor = tmp_path / "gpubench-vk"
    executor.write_text(
        "#!/bin/sh\n"
        "case \"$2\" in\n"
        "  early) echo 'setup failed' >&2; exit 2 ;;\n"
        "  reported) echo '{\"test\":\"reported\",\"status\":\"fail\"}'; exit 1 ;;\n"
        "  interrupted) printf '%s\\n' '{\"test\":\"completed\",\"status\":\"ok\"}'; "
        "printf '%s' '{\"test\":\"broken'; kill -KILL \"$$\" ;;\n"
        "  next) echo '{\"test\":\"next\",\"status\":\"ok\"}' ;;\n"
        "esac\n"
    )
    executor.chmod(0o755)
    out = tmp_path / "records"

    subprocess.run(
        [
            "bash", str(TOOLS / "run-suite.sh"), "--api", "vk", "--bin", str(tmp_path),
            "--out", str(out), "--plans", str(plan),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )

    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [(row["test"], row["status"]) for row in rows] == [
        ("early", "fail"), ("reported", "fail"), ("completed", "ok"),
        ("interrupted", "fail"), ("next", "ok"),
    ]
    assert "code 2" in rows[0]["error"]
    assert "code 137" in rows[3]["error"]
    assert "setup failed" in (out / "log.txt").read_text()
    assert not list(out.glob(".executor.*"))


@pytest.mark.parametrize(("limit", "timer_error"), [("1", False), ("150ms", True)])
def test_suite_runner_stops_executor_when_timer_expires_or_fails(tmp_path, monkeypatch, limit, timer_error):
    monkeypatch.setenv("GB_LINE_TIMEOUT", limit)
    plan = tmp_path / "plan.txt"
    plan.write_text("quick suite render.draws\n")
    executor = tmp_path / "gpubench-d3d12"
    executor.write_text("#!/bin/sh\nexec sleep 3\n")
    executor.chmod(0o755)
    out = tmp_path / "records"

    result = subprocess.run(
        ["bash", str(TOOLS / "run-suite.sh"), "--api", "d3d12", "--bin", str(tmp_path),
         "--out", str(out), "--plans", str(plan)],
        check=True, capture_output=True, text=True, timeout=10,
    )
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [(row["depth"], row["status"]) for row in rows] == [(1, "fail"), (4, "fail")]
    assert all("code 137" in row["error"] for row in rows)
    assert ("sleep" in result.stderr) == timer_error


@pytest.mark.parametrize(
    "runner, api",
    [("run-linux.sh", "vk"), ("run-linux.sh", "gl"), ("run-linux.sh", "d3d12"), ("run-macos.sh", "mtl")],
)
def test_record_runner_executes_and_records_literal_plans(tmp_path, runner, api):
    plan = tmp_path / "plan[1].txt"
    plan.write_text("first suite literal\n")
    (tmp_path / "plan1.txt").write_text("second suite wildcard\n")
    extra = tmp_path / "extra.txt"
    extra.write_text("third suite extra\n")
    # gpubench-gl and the D3D executors name the GPU differently in --info
    name_key = {"gl": "renderer", "d3d12": "adapter"}.get(api, "device_name")
    stubs = {
        f"gpubench-{api}": (
            f"if [ \"$1\" = --info ]; then printf '{{\"{name_key}\":\"test\"}}\\n'; "
            "else printf '{\"test\":\"%s\",\"status\":\"ok\"}\\n' \"$2\"; fi"
        ),
        "sw_vers": "printf 'test\\n'",
        **({"gpubench-vk": "printf '{\"device_name\":\"vk-device\",\"driver_info\":\"Mesa (git-abcdef1234)\"}\\n'"}
           if api == "d3d12" else {}),
        "sudo": "exit 1",
        "journalctl": "exit 0",
    }
    for name, command in stubs.items():
        executable = tmp_path / name
        executable.write_text(f"#!/bin/sh\n{command}\n")
        executable.chmod(0o755)

    record_root = tmp_path / "records"
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}", GB_COOLDOWN_CMD="")
    subprocess.run(
        [
            "bash", str(TOOLS / runner), "--plans", f"{plan}\n{extra}",
            "--out-root", str(record_root), "--bin", str(tmp_path),
            *(["--api", api] if runner == "run-linux.sh" else []),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    meta_path, = record_root.rglob("meta.json")
    meta = json.loads(meta_path.read_text())
    assert meta["runner"]["plans"] == f"{plan} {extra}"
    assert meta["gpu"]["name"] == "test"
    if api == "d3d12":
        assert meta["mesa_sha"] is None  # the Vulkan probe names no vendor or device
    results = [json.loads(line) for line in meta_path.with_name("results.jsonl").read_text().splitlines()]
    assert [result["test"] for result in results] == ["literal", "extra"]


@pytest.mark.parametrize("vk_ids, mesa", [((0x10005, 0x6040), "abcdef1"), ((0x10de, 0x2684), None)])
def test_d3d_record_names_its_adapter_and_ties_mesa_to_it(tmp_path, vk_ids, mesa):
    # gpubench-vk may pick a different GPU than the D3D executor
    stubs = {
        "gpubench-d3d11": (
            "if [ \"$1\" = --info ]; then printf '{\"api\":\"d3d11\",\"adapter\":\"d3d-gpu\",\"vendor_id\":65541,\"device_id\":24640}\\n'; "
            "else printf '{\"test\":\"%s\",\"status\":\"ok\"}\\n' \"$2\"; fi"
        ),
        "gpubench-vk": "printf '{\"device_name\":\"vk-gpu\",\"driver_info\":\"Mesa (git-abcdef1234)\","
                       f"\"vendor_id\":\"{vk_ids[0]:#x}\",\"device_id\":\"{vk_ids[1]:#x}\"}}\\n'",
        "sudo": "exit 1",
        "journalctl": "exit 0",
    }
    for name, command in stubs.items():
        executable = tmp_path / name
        executable.write_text(f"#!/bin/sh\n{command}\n")
        executable.chmod(0o755)
    plan = tmp_path / "plan.txt"
    plan.write_text("only suite one\n")
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}", GB_COOLDOWN_CMD="")
    subprocess.run(
        ["bash", str(TOOLS / "run-linux.sh"), "--api", "d3d11", "--plans", str(plan),
         "--out-root", str(tmp_path / "records"), "--bin", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=10,
    )

    meta_path, = (tmp_path / "records").rglob("meta.json")
    meta = json.loads(meta_path.read_text())
    assert meta["gpu"]["name"] == "d3d-gpu"
    assert meta["mesa_sha"] == mesa
    assert meta_path.parent.name.endswith(mesa or "unknown")


@pytest.mark.parametrize("message, stops", [
    ("thunderbolt 0-0: tunnel reset acknowledgment timed out", False),
    ("aurora 406400000.gpu: GPU fault", True),
])
def test_linux_runner_filters_the_kernel_log_without_the_hostname(tmp_path, message, stops):
    # A hostname that contains "aurora" must not turn every line into a GPU line.
    stubs = {
        "gpubench-vk": (
            "if [ \"$1\" = --info ]; then printf '{\"device_name\":\"test\"}\\n'; "
            "else printf '{\"test\":\"%s\",\"status\":\"ok\"}\\n' \"$2\"; fi"
        ),
        "journalctl": (
            "host=' my-aurora-mac'\n"
            "for arg; do [ \"$arg\" = --no-hostname ] && host=; done\n"
            f"printf 'Jan 01 00:00:00%s kernel: %s\\n' \"$host\" '{message}'"
        ),
        "sudo": "exit 1",
    }
    for name, command in stubs.items():
        executable = tmp_path / name
        executable.write_text(f"#!/bin/sh\n{command}\n")
        executable.chmod(0o755)
    plan = tmp_path / "plan.txt"
    plan.write_text("first suite one\nsecond suite two\n")
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}", GB_COOLDOWN_CMD="")
    subprocess.run(
        ["bash", str(TOOLS / "run-linux.sh"), "--plans", str(plan),
         "--out-root", str(tmp_path / "records"), "--bin", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=10,
    )

    meta_path, = (tmp_path / "records").rglob("meta.json")
    health = json.loads(meta_path.read_text())["health"]
    assert health["stopped"] == ("after chunk first" if stops else None)
    assert (message in health["gpu_log_lines"]) == stops
    assert "my-aurora-mac" not in json.dumps(health)


def test_linux_runner_rejects_an_unknown_api(tmp_path):
    record_root = tmp_path / "records"
    result = subprocess.run(
        ["bash", str(TOOLS / "run-linux.sh"), "--api", "mtl", "--out-root", str(record_root)],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 2
    assert "--api must be vk, gl, d3d11 or d3d12" in result.stderr
    assert not record_root.exists()


def test_suite_runner_maps_a_lane_named_after_the_api_to_its_executor(tmp_path, monkeypatch):
    monkeypatch.delenv("GB_VERIFY", raising=False)
    plan = tmp_path / "plan.txt"
    plan.write_text("gl-draws gl render.draws --depths 1\n")
    executor = tmp_path / "gpubench-gl"
    executor.touch(mode=0o755)

    result = subprocess.run(
        [
            "bash", str(TOOLS / "run-suite.sh"), "--api", "gl", "--bin", str(tmp_path),
            "--out", str(tmp_path / "records"), "--plans", str(plan), "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    assert result.stdout.strip() == f"{executor} --test render.draws --depths 1 --verify"


@pytest.mark.parametrize(("plan_lane", "lane_option", "partial"),
                         [("suite", "", False), ("d3d12", "", True), ("suite", "--lane experiment ", True)])
@pytest.mark.parametrize("depth_option", ["", "--depths +01,4,"])
def test_d3d_executor_exit_keeps_missing_depths_and_parameters(tmp_path, plan_lane, lane_option,
                                                               partial, depth_option):
    plan = tmp_path / "plan.txt"
    plan.write_text(f"draws {plan_lane} render.draws {lane_option}--param mode=direct {depth_option}\n")
    executor = tmp_path / "gpubench-d3d12"
    lane = "experiment" if lane_option else "suite"
    row = {"info": {"depth": 4}, "lane": lane, "test": "render.draws", "depth": 1, "status": "ok"}
    prefix = "printf '%s\\n' '" + json.dumps(row) + "'\n" if partial else ""
    executor.write_text("#!/bin/sh\n" + prefix + "exit 139\n")
    executor.chmod(0o755)
    out = tmp_path / "records"
    subprocess.run(
        ["bash", str(TOOLS / "run-suite.sh"), "--api", "d3d12", "--bin", str(tmp_path),
         "--out", str(out), "--plans", str(plan)],
        check=True, capture_output=True, text=True, timeout=10,
    )
    lines = (out / "results.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    if partial:
        assert lines[0] == json.dumps(row)
    assert [item["depth"] for item in rows] == [1, 4]
    assert [item["status"] for item in rows] == ["ok" if partial else "fail", "fail"]
    assert all(item["lane"] == lane for item in rows)
    for item in rows:
        if item["status"] == "fail":
            assert item["params"] == {"mode": "direct"}
            assert item["mode"] == "queue"
            assert item["invocation"]["chunk"] == "draws"


def test_d3d_executor_exit_respects_depth_list_limit(tmp_path):
    plan = tmp_path / "plan.txt"
    depths = ",".join(str(depth) for depth in range(1, 18))
    plan.write_text(f"core suite render.draws --depths {depths}\n")
    executor = tmp_path / "gpubench-d3d11"
    completed = [{"test": "render.draws", "depth": depth, "status": "fail" if depth == 1 else "ok"}
                 for depth in range(1, 17)]
    lines = [json.dumps(row) for row in completed]
    executor.write_text("#!/bin/sh\nprintf '%s\\n' " + " ".join(f"'{line}'" for line in lines) + "\nexit 1\n")
    executor.chmod(0o755)
    out = tmp_path / "records"
    subprocess.run(["bash", str(TOOLS / "run-suite.sh"), "--api", "d3d11", "--bin", str(tmp_path),
                    "--out", str(out), "--plans", str(plan)],
                   check=True, capture_output=True, text=True, timeout=10)
    assert (out / "results.jsonl").read_text().splitlines() == lines


@pytest.mark.parametrize(("mode", "depth_option", "status", "failed_depth", "exit_code"), [
    ("queue", "--depths 1,1", "ok", 1, 2),
    ("procs", "", "skip", 4, 143),
    ("queues", "--depths 1,8", "skip", 8, 143),
])
def test_d3d_executor_exit_accounts_for_each_attempt(tmp_path, mode, depth_option, status,
                                                     failed_depth, exit_code):
    plan = tmp_path / "plan.txt"
    plan.write_text(f"draws suite render.draws --mode {mode} --param mode=direct {depth_option}\n")
    executor = tmp_path / "gpubench-d3d12"
    row = {"lane": "suite", "test": "render.draws", "params": {"mode": "direct"},
           "mode": mode, "depth": 1, "status": status}
    completed = json.dumps(row)
    executor.write_text(f"#!/bin/sh\nprintf '%s\\n' '{completed}'\nexit {exit_code}\n")
    executor.chmod(0o755)
    out = tmp_path / "records"
    subprocess.run(["bash", str(TOOLS / "run-suite.sh"), "--api", "d3d12", "--bin", str(tmp_path),
                    "--out", str(out), "--plans", str(plan)],
                   check=True, capture_output=True, text=True, timeout=10)
    existing, failed = (out / "results.jsonl").read_text().splitlines()
    assert existing == completed
    assert json.loads(failed).items() >= dict(row, depth=failed_depth, status="fail").items()


def test_direct3d_fixed_depths_on_early_exit(tmp_path):
    plan = tmp_path / "plan.txt"
    plan.write_text("core suite sync.signal --param kind=host --param kind=queue --depths 1,4\n"
                    "core suite sync.signal --param kind=queue --param kind=host --depths 1,4\n"
                    "core suite compile.pso --param kind=compute --param count=32\n"
                    "core suite compile.pso --param kind=graphics --param count=32\n")
    executor = tmp_path / "gpubench-d3d12"
    completed = {"lane": "suite", "test": "sync.signal", "params": {"kind": "host", "work": "compute.light"},
                 "depth": 1, "mode": "queue", "status": "fail"}
    executor.write_text("#!/bin/sh\ncase \"$*\" in *'kind=host --param kind=queue'*) printf '%s\\n' '" + json.dumps(completed)
                        + "' ;; esac\nexit 1\n")
    executor.chmod(0o755)
    out = tmp_path / "records"
    subprocess.run(["bash", str(TOOLS / "run-suite.sh"), "--api", "d3d12", "--bin", str(tmp_path),
                    "--out", str(out), "--plans", str(plan)],
                   check=True, capture_output=True, text=True, timeout=10)
    lines = (out / "results.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert rows[0] == completed
    assert [(row["test"], row["params"]["kind"], row["mode"], row["depth"]) for row in rows] == [
        ("sync.signal", "host", "queue", 1), ("sync.signal", "queue", "queues", 2),
        ("compile.pso", "compute", "queue", 1), ("compile.pso", "graphics", "queue", 1),
    ]
    assert rows[1]["params"]["work"] == "compute.light"
    assert lines[1].split('"invocation"')[0].count('"kind"') == 1


def test_runtime_failure_quotes_invocation_control_characters(tmp_path):
    tag = 'tag\x1b"ñ'
    plan = tmp_path / "plan.txt"
    plan.write_text(f"core rt rt.scene --tag {tag}\n")
    executor = tmp_path / "gpubench-rt-vk"
    executor.write_text("#!/bin/sh\nexit 2\n")
    executor.chmod(0o755)
    out = tmp_path / "records"
    subprocess.run(["bash", str(TOOLS / "run-suite.sh"), "--api", "vk", "--bin", str(tmp_path),
                    "--out", str(out), "--plans", str(plan)],
                   check=True, capture_output=True, text=True, timeout=10)
    row = json.loads((out / "results.jsonl").read_text())
    assert row["invocation"]["options"] == f"--tag {tag}"
    assert row["lane"] == "rt" and row["depth"] == 0


@pytest.mark.parametrize("setting,flag", [(None, True), ("1", True), ("0", False)])
def test_gl_pair_runner_verifies_every_row_by_default(tmp_path, monkeypatch, setting, flag):
    if setting is None:
        monkeypatch.delenv("GB_VERIFY", raising=False)
    else:
        monkeypatch.setenv("GB_VERIFY", setting)
    calls = tmp_path / "calls.txt"
    executor = tmp_path / "gpubench-gl"
    executor.write_text(f"#!/bin/sh\necho \"$*\" >> '{calls}'\n")
    executor.chmod(0o755)
    monkeypatch.setenv("GB_GL_BIN", str(executor))
    subprocess.run(["sh", str(TOOLS / "run-gl-pair.sh"), str(tmp_path / "out")],
                   check=True, capture_output=True, text=True, timeout=10)
    runs = [line.split() for line in calls.read_text().splitlines() if "--test" in line.split()]
    assert len(runs) == 18  # nine workloads, native GL and Zink
    assert all(("--verify" in run) == flag for run in runs)


def test_shell_scripts_parse_with_system_bash():
    for script in sorted(TOOLS.glob("*.sh")):
        result = subprocess.run(
            ["/bin/bash", "-n", str(script)],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0, f"{script.name}: {result.stderr}"
