# SPDX-License-Identifier: GPL-2.0-only
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))


def load(file):
    path = TOOLS / file
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fleet = load("train-gate.py")
cal = load("batch-enrollment/calibrate.py")


def dump(path, data):
    path.write_text(json.dumps(data))


def test_request_is_content_addressed_and_stale_pr_is_never_updated(tmp_path, monkeypatch):
    repo = tmp_path/"repo"
    subprocess.run(["git", "init", "-q", repo], check=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, "-c", "user.name=Test",
                                        "-c", "user.email=t@example.org", *args], text=True).strip()
    git("commit", "-q", "--allow-empty", "-m", "base")
    base = git("rev-parse","HEAD")
    git("checkout","-qb","feature")
    git("commit", "-q", "--allow-empty", "-m", "feature")
    head = git("rev-parse","HEAD")
    git("checkout","-q","--detach",base)
    git("merge","--no-ff","feature","-m","train")
    tip = git("rev-parse","HEAD")
    args = SimpleNamespace(tree=repo, base=base, candidate=tip, boards=["j700","j773g"],
                           kind="mesa", member=["15:"+head], spool=tmp_path/"jobs")
    job = fleet.request(args)
    assert job == fleet.request(args)
    assert fleet.finish(job, False) == 2
    req = fleet.read(job/"request.json")
    def response(cmd, **kwargs):
        assert cmd[0:2] == ["gh","api"]
        if "/git/ref/" in cmd[2]:
            return json.dumps({"object":{"sha":base}})
        assert cmd[2].endswith("/pulls/15")
        return json.dumps({"state":"open","head":{"sha":base},"base":{"ref":"aurora-wip"}})
    monkeypatch.setattr(fleet.subprocess,"check_output",response)
    with pytest.raises(ValueError,match="PR moved"):
        fleet.publish(job,req,"GPU batch PASS")


def test_one_owned_comment_is_edited_on_last_pr(tmp_path, monkeypatch):
    base, tip = "1"*40,"2"*40
    req = {"kind":"mesa","base":base,"members":[{"number":1,"head":tip},{"number":6,"head":tip}]}
    marker = "<!-- gpubench-fleet-gate -->"
    writes = []
    def response(cmd, **kwargs):
        route = cmd[2]
        if "/git/ref/" in route:
            result = {"object":{"sha":base}}
        elif "/pulls/" in route:
            result = {"state":"open","head":{"sha":tip},"base":{"ref":"aurora-wip"}}
        elif route == "user":
            result = {"login":"owner"}
        elif route.endswith("/6/comments"):
            result = [[{"id":99,"user":{"login":"owner"},"body":"old "+marker},
                       {"id":100,"user":{"login":"someone"},"body":marker}]]
        else:
            assert route.endswith("/comments/99") and "PATCH" in cmd
            writes.append(json.loads(kwargs["input"])["body"])
            result = {}
        return json.dumps(result)
    monkeypatch.setattr(fleet.subprocess,"check_output",response)
    fleet.publish(tmp_path/"job",req,"new")
    assert writes == ["new "+marker]


def test_kernel_slowdown_needs_crossover_and_calibration(tmp_path):
    meta = {"board":"j773g","kernel_notes_sha256":"hash"}
    perf = {k:{"median_us":{"A":10,"B":10},"noise":0.01} for k in fleet.CASES}
    base = {"executors_sha256":{"vk":"v"},"identity":{"A":"driver"},"crcs":{"test":"a"},
            "visual_only":False,"verdict":"PASS","requested_sha":{"A":"f"*40},"kernel":"stock","perf":perf}
    second = json.loads(json.dumps(base))
    path = tmp_path/"calibration.json"
    with pytest.raises(ValueError,match="missing cross-boot"):
        fleet.cross_boot(base,second,meta,path)
    dump(path,dict(board="apple,j773g",kernel="stock",kernel_notes_sha256="hash",mesa="f"*40,
                   boot_ids=["first","second"],input_verdicts=["PASS","PASS"],
                   cases={k:{"change":0.01} for k in perf}))
    assert fleet.cross_boot(base,second,meta,path)[0] == "PASS"
    second["perf"]["gl/render.postfx"]["median_us"] = {"A":12,"B":12}
    assert fleet.cross_boot(base,second,meta,path)[0] == "FLAG"
    second.update(verdict="FLAG",findings=[["FLAG","A game.gfxr frame/call 2 differs from golden"]])
    assert fleet.cross_boot(base,second,meta,path)[0] == "FAIL"


def kernel_run(us, noise=0.01, **more):
    perf = {k:{"median_us":{"A":us.get(k, 10),"B":us.get(k, 10)},"noise":noise} for k in fleet.CASES}
    return dict({"executors_sha256":{"vk":"v"},"identity":{"A":"driver"},"crcs":{"test":"a"},
                 "visual_only":False,"verdict":"PASS","requested_sha":{"A":"f"*40},"kernel":"base-build",
                 "perf":perf}, **more)


@pytest.mark.parametrize("candidate,restored,expected", [
    ({}, {}, ("PASS", "three-boot crossover")),
    # A 12 % candidate slowdown on one case.
    ({"gl/render.postfx": 11.2}, {}, ("FLAG", "gl/render.postfx needs boot crossover")),
    # The base build itself moved 6 % between its two boots.
    ({}, {"vk/compute.fp16": 10.6}, ("FLAG", "vk/compute.fp16 needs boot crossover")),
    # A steady drift across the three boots is not a candidate slowdown.
    ({"vk/render.postfx": 10.2}, {"vk/render.postfx": 10.4}, ("PASS", "three-boot crossover")),
])
def test_kernel_three_boot_crossover(tmp_path, candidate, restored, expected):
    # No calibration file: the restored boot of the base build supplies the floor.
    meta = {"board":"j700","kernel_notes_sha256":"hash"}
    result = fleet.cross_boot(kernel_run({}), kernel_run(candidate), meta, tmp_path/"none.json",
                              kernel_run(restored))
    assert result == expected


def test_kernel_crossover_needs_a_clean_restored_boot(tmp_path):
    meta = {"board":"j700","kernel_notes_sha256":"hash"}
    base = kernel_run({})
    assert fleet.cross_boot(base, kernel_run({}), meta, tmp_path/"none.json",
                            kernel_run({}, verdict="FLAG"))[0] == "FLAG"
    assert fleet.cross_boot(base, kernel_run({}), meta, tmp_path/"none.json",
                            kernel_run({}, crcs={"test":"b"}))[1] == "cross-boot CRC change"
    with pytest.raises(ValueError, match="identity"):
        fleet.cross_boot(base, kernel_run({}), meta, tmp_path/"none.json",
                         kernel_run({}, identity={"A":"other"}))


def measured_kernel_job(job, board, *, visual=False):
    req = dict(kind="kernel", base="a"*40, candidate="b"*40, mesa="f"*40)
    dump(job/"request.json", req)
    token = fleet.digest(job/"request.json")
    boots = {}
    for arm in ("base", "candidate", "restored"):
        row = job/board/arm
        (row/"run").mkdir(parents=True)
        kernel = "candidate" if arm == "candidate" else "base"
        boots[arm] = dict(gpu_faults=0, new_kernel_errors=0, failed_units=0)
        run = kernel_run({}, kernel=kernel, visual_only=visual, scope="gpubench + captures",
                         requested_sha=dict(A=req["mesa"], B=req["mesa"]), findings=[], kernel_faults=[],
                         crcs={case: dict(A="12345678", B="12345678") for case in fleet.CASES},
                         replays=[dict(arm=s, trace="game.gfxr", frame="2", bad_fraction=0,
                                       region_bad_fraction=None) for s in "AB"])
        if visual:
            run["perf"] = {}
        for timing in run["perf"].values():
            timing["verdict"] = "PASS"
        dump(row/"run/summary.json", run)
        dump(row/"row.json", dict(board=board, arm=arm, boot_id=arm, release=kernel,
                                  kernel_commit=req[kernel], build_id=kernel, request_sha256=token,
                                  manifest_sha256="1"*64, mesa_libs_sha256=dict(gl="2"*64, vk="3"*64),
                                  capture_frames=1, summary_sha256=fleet.digest(row/"run/summary.json")))
    dump(job/board/"health.json", dict(request_sha256=token, restored=True, boots=boots))
    return req


@pytest.mark.parametrize("field,value,reason", [
    ("manifest_sha256", "4"*64, "corpus changed across boots"),
    ("mesa_libs_sha256", dict(gl="2"*64, vk="4"*64), "Mesa library bytes changed"),
    ("mesa_libs_sha256", None, "Mesa library bytes changed"),
])
def test_measured_restore_requires_the_same_inputs(tmp_path, field, value, reason):
    req = measured_kernel_job(tmp_path, "j700")
    assert fleet.board_result(tmp_path, req, "j700") == ("PASS", "three-boot crossover")
    path = tmp_path/"j700/restored/row.json"
    row = fleet.read(path)
    if value is None:
        del row[field]
    else:
        row[field] = value
    dump(path, row)
    with pytest.raises(ValueError, match=reason):
        fleet.board_result(tmp_path, req, "j700")


@pytest.mark.parametrize("verdict,reason", [
    ("FLAG", "restored boot inconclusive"),
    ("FAIL", "restored boot inconclusive"),
    ("PASS", "cross-boot CRC change"),
])
def test_visual_only_checks_the_measured_restore(tmp_path, verdict, reason):
    req = measured_kernel_job(tmp_path, "j516s", visual=True)
    assert fleet.board_result(tmp_path, req, "j516s") == ("PASS", "visual only")
    row = tmp_path/"j516s/restored"
    run = fleet.read(row/"run/summary.json")
    if verdict == "PASS":
        # Both arms still agree within this boot.
        run["crcs"]["gl/render.postfx"] = dict(A="87654321", B="87654321")
    else:
        # Replay stops at the first mismatch. A failure on A flags the baseline.
        if verdict == "FLAG":
            run["replays"].pop()
        shot = run["replays"][-1]
        shot["bad_fraction"] = 0.1
        run.update(verdict=verdict, findings=[[verdict, f"{shot['arm']} game.gfxr frame/call 2 differs from golden"]])
    dump(row/"run/summary.json", run)
    meta = fleet.read(row/"row.json")
    meta["summary_sha256"] = fleet.digest(row/"run/summary.json")
    dump(row/"row.json", meta)
    assert fleet.board_result(tmp_path, req, "j516s") == ("FLAG", reason)


def test_roster_controls_visual_checks_and_allows_unmeasured_restore(tmp_path, monkeypatch):
    board = "fixture"
    monkeypatch.setitem(fleet.BOARDS, board, {"visual_only": True})
    req = measured_kernel_job(tmp_path, board, visual=True)
    row = tmp_path/board/"restored"
    path = row/"row.json"
    meta = fleet.read(path)
    del meta["summary_sha256"]
    dump(path, meta)
    with pytest.raises(ValueError, match="incomplete restored"):
        fleet.board_result(tmp_path, req, board)
    for key in ("manifest_sha256", "mesa_libs_sha256", "capture_frames"):
        del meta[key]
    (row/"run/summary.json").unlink()
    dump(path, meta)
    assert fleet.board_result(tmp_path, req, board) == ("PASS", "visual only")
    monkeypatch.setitem(fleet.BOARDS, board, {"visual_only": False})
    with pytest.raises(ValueError, match="tested arms differ"):
        fleet.board_result(tmp_path, req, board)


def test_same_boot_is_not_calibration(tmp_path):
    run = {"requested_sha":{"A":"m","B":"m"},"visual_only":False,"replays":[{}],"scope":"gpubench + captures"}
    (tmp_path/"run").mkdir()
    dump(tmp_path/"run/summary.json",run)
    for name in ("before","after"):
        dump(tmp_path/(name+".json"),dict(boot="uuid",kernel="k",kernel_notes_sha256="h",compatible="apple,j700"))
    with pytest.raises(ValueError,match="same boot"):
        cal.measure(tmp_path,tmp_path)


def test_cs2_receipt_demands_visible_source_regression(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    importer = load("add-flicker-capture.py")
    trace = tmp_path/"scene.gfxr"
    trace.write_bytes(b"fixture")
    good, bad = tmp_path/"good.png", tmp_path/"bad.png"
    Image.new("RGB",(10,10)).save(good)
    Image.new("RGB",(10,10),(0,0,70)).save(bad)
    def item(path):
        return {"file":path.name,"sha256":fleet.digest(path)}
    manifest = tmp_path/"corpus.json"
    dump(manifest,dict(device="target",captures=[dict(file="tri.gfxr",sha256="a",frames={},
                                                       replayer=dict(version="v",sha256="b"))]))
    entry = dict(good=item(good),bad=item(good),roi=[0,0,5,5])
    receipt = dict(source_device="target",good_mesa="a"*40,bad_mesa="b"*40,trace=item(trace),
                   frames={"2":entry,"3":dict(entry)})
    src = tmp_path/"receipt.json"
    dump(src,receipt)
    with pytest.raises(ValueError,match="do not distinguish"):
        importer.assemble(manifest,src)
    receipt["frames"]["3"]["bad"] = item(bad)
    dump(src,receipt)
    result = importer.assemble(manifest,src)
    out = result["captures"][-1]
    assert out["file"] == str(trace) and out["frames"]["3"]["file"] == str(good)


def fake_kit_inputs(tmp_path, monkeypatch):
    import hashlib
    kit = load("fleet-kit.py")
    corpus, bins, caps = tmp_path/"corpus", tmp_path/"bin", tmp_path/"caps"
    for d in (corpus/"goldens/b1", bins, caps):
        d.mkdir(parents=True)
    for name in ("gpubench-gl", "gpubench-vk", "gfxrecon-replay", "eglretrace"):
        (bins/name).write_bytes(name.encode())
    (caps/"t.gfxr").write_bytes(b"capture")
    (corpus/"goldens/b1/t.png").write_bytes(b"png")
    h = lambda b: hashlib.sha256(b).hexdigest()
    manifest = {"device":"GPU","captures":[{"file":"t.gfxr","sha256":h(b"capture"),
                "frames":{"1":{"file":"goldens/b1/t.png","sha256":h(b"png")}},
                "replayer":{"sha256":h(b"gfxrecon-replay"),"version":"v"}}]}
    dump(corpus/"b1.json", manifest)
    monkeypatch.setattr(kit, "CORPUS", corpus)
    return kit, bins, caps


def test_fleet_kit_is_reproducible_and_complete(tmp_path, monkeypatch):
    import tarfile
    kit, bins, caps = fake_kit_inputs(tmp_path, monkeypatch)
    for name in ("a", "b"):
        kit.main(["--boards","b1","--bin",str(bins),"--captures",str(caps),"--out",str(tmp_path/f"{name}.tar.gz")])
    assert (tmp_path/"a.tar.gz").read_bytes() == (tmp_path/"b.tar.gz").read_bytes()
    with tarfile.open(tmp_path/"a.tar.gz") as tar:
        names = set(tar.getnames())
        assert json.load(tar.extractfile("fleet/fleet-boards.json")) == fleet.BOARDS
        assert {"fleet/fleet_row.py","fleet/batch-gate.py","fleet/bin/gpubench-vk","fleet/bin/gfxrecon-replay",
                "fleet/corpus/b1.json","fleet/corpus/t.gfxr","fleet/corpus/goldens/b1/t.png","fleet/SHA256SUMS"} <= names
        assert tar.getmember("fleet/bin/gpubench-vk").mode == 0o755
        sums = tar.extractfile("fleet/SHA256SUMS").read().decode()
    assert "./corpus/goldens/b1/t.png" in sums and "./bin/gfxrecon-replay" in sums
    with pytest.raises(FileExistsError):
        kit.main(["--boards","b1","--bin",str(bins),"--captures",str(caps),"--out",str(tmp_path/"a.tar.gz")])


@pytest.mark.parametrize("broken,reason", [
    ("bin/gfxrecon-replay", "not the replayer"),
    ("caps/t.gfxr", "not the capture"),
    ("corpus/goldens/b1/t.png", "golden differs"),
])
def test_fleet_kit_refuses_what_the_manifest_does_not_pin(tmp_path, monkeypatch, broken, reason):
    kit, bins, caps = fake_kit_inputs(tmp_path, monkeypatch)
    (tmp_path/broken).write_bytes(b"other")
    with pytest.raises(ValueError, match=reason):
        kit.main(["--boards","b1","--bin",str(bins),"--captures",str(caps),"--out",str(tmp_path/"k.tar.gz")])
    assert not (tmp_path/"k.tar.gz").exists()
