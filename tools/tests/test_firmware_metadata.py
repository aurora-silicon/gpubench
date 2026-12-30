# SPDX-License-Identifier: GPL-2.0-only
import importlib.util
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


TOOLS = Path(__file__).resolve().parents[1]


def _load_upload_module():
    spec = importlib.util.spec_from_file_location("gpubench_upload", TOOLS / "upload.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


UPLOAD = _load_upload_module()


def _write_stub(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def _run_linux(tmp_path: Path, dt_files: dict[str, bytes], journal_lines: list[str]) -> dict[str, object]:
    dt_dir = tmp_path / "chosen"
    dt_dir.mkdir()
    for name, content in dt_files.items():
        (dt_dir / name).write_bytes(content)

    plan = tmp_path / "plan.txt"
    plan.write_text("quick suite compute.light\n", encoding="utf-8")

    _write_stub(
        tmp_path,
        "gpubench-vk",
        'if [ "$1" = --info ]; then printf \'{"device_name":"test-gpu"}\\n\'; '
        'else printf \'{"test":"%s","status":"ok"}\\n\' "$2"; fi',
    )
    _write_stub(tmp_path, "sudo", "exit 1")
    journal_payload = "\n".join(journal_lines)
    _write_stub(
        tmp_path,
        "journalctl",
        f"printf '%s\\n' {shlex.quote(journal_payload)}" if journal_lines else "exit 0",
    )

    record_root = tmp_path / "records"
    env = dict(
        os.environ,
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        GB_COOLDOWN_CMD="",
        _GB_DT_CHOSEN_DIR=str(dt_dir),
    )
    subprocess.run(
        [
            "bash", str(TOOLS / "run-linux.sh"),
            "--device", "test-device",
            "--plans", str(plan),
            "--out-root", str(record_root),
            "--bin", str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    meta_path, = record_root.rglob("meta.json")
    meta, results = UPLOAD.load_record(meta_path.parent)
    assert meta["schema"] == "gpubench-record/1"
    assert len(results) == 1
    UPLOAD.build_event(meta_path.parent)
    return meta


def _run_macos(tmp_path: Path, profiler_stub: str | None) -> tuple[dict[str, object], str]:
    plan = tmp_path / "plan.txt"
    plan.write_text("quick suite compute.light\n", encoding="utf-8")

    _write_stub(
        tmp_path,
        "gpubench-mtl",
        'if [ "$1" = --info ]; then printf \'{"device_name":"test-metal"}\\n\'; '
        'else printf \'{"test":"%s","status":"ok"}\\n\' "$2"; fi',
    )
    _write_stub(tmp_path, "sudo", "exit 1")
    if profiler_stub is not None:
        _write_stub(tmp_path, "sw_vers", "printf '27.4\\n'")
        _write_stub(tmp_path, "pmset", "exit 0")
        _write_stub(tmp_path, "sysctl", "printf '{ 0.10 0.20 0.30 }\\n'")
        _write_stub(tmp_path, "system_profiler", profiler_stub)

    record_root = tmp_path / "records"
    env = dict(
        os.environ,
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        GB_COOLDOWN_CMD="",
    )
    subprocess.run(
        [
            "bash", str(TOOLS / "run-macos.sh"),
            "--device", "test-mac",
            "--plans", str(plan),
            "--out-root", str(record_root),
            "--bin", str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    meta_path, = record_root.rglob("meta.json")
    raw_text = meta_path.read_text(encoding="utf-8")
    meta, results = UPLOAD.load_record(meta_path.parent)
    assert meta["schema"] == "gpubench-record/1"
    assert len(results) == 1
    UPLOAD.build_event(meta_path.parent)
    return meta, raw_text


@pytest.mark.parametrize(
    "dt_files, journal_lines, expected",
    [
        ({"aurora,os-fw-version": b"27.4\x00"}, [], "27.4"),
        ({"aurora,system-fw-version": b"  20457.80.49.0.1 \n\x00"}, [], "20457.80.49.0.1"),
        (
            {
                "aurora,os-fw-version": b"27.4\x00",
                "aurora,system-fw-version": b"20457.80.49.0.1\x00",
            },
            [],
            "27.4",
        ),
        (
            {
                "aurora,os-fw-version": b"27.4\x00",
                "asahi,os-fw-version": b"13.5\x00",
                "asahi,system-fw-version": b"13822.1.2\x00",
            },
            [],
            "27.4",
        ),
        (
            {
                "aurora,system-fw-version": b"20457.80.49.0.1\x00",
                "asahi,os-fw-version": b"13.5\x00",
            },
            [],
            "20457.80.49.0.1",
        ),
        (
            {
                "aurora,os-fw-version": b"\x00\n",
                "aurora,system-fw-version": b"20457.80.49.0.1\x00",
                "asahi,os-fw-version": b"13.5\x00",
            },
            [],
            "20457.80.49.0.1",
        ),
        (
            {
                "aurora,os-fw-version": b"\x00",
                "aurora,system-fw-version": b" \x00\n",
                "asahi,os-fw-version": b"13.5\x00",
            },
            [],
            "13.5",
        ),
        (
            {
                "aurora,os-fw-version": b"\x00",
                "aurora,system-fw-version": b"\x00",
                "asahi,os-fw-version": b" \x00\n",
                "asahi,system-fw-version": b"13822.1.2\x00",
            },
            [],
            "13822.1.2",
        ),
        ({"asahi,os-fw-version": b"13.5\x00"}, [], "13.5"),
        (
            {
                "asahi,os-fw-version": b"27.2\x00",
                "asahi,system-fw-version": b"13822.1.2\x00",
            },
            [],
            "27.2",
        ),
        ({"asahi,system-fw-version": b"  13822.1.2 \n\x00"}, [], "13822.1.2"),
        (
            {
                "asahi,os-fw-version": b" \x00\n",
                "asahi,system-fw-version": b"20457.80.49.0.1\x00",
            },
            [],
            "20457.80.49.0.1",
        ),
        (
            {},
            ["Jan 01 00:00:00 kernel: aurora 406400000.gpu: GPU firmware version 13.5"],
            "13.5",
        ),
        (
            {},
            ["Jan 01 00:00:00 kernel: brcmfmac: brcmf_c_preinit_dcmds: Firmware version = 01-46bb1917"],
            None,
        ),
        ({}, [], None),
    ],
)
def test_linux_runner_firmware_detection(tmp_path, dt_files, journal_lines, expected):
    meta = _run_linux(tmp_path, dt_files, journal_lines)
    assert meta["firmware"] == expected


def test_macos_runner_firmware_from_system_profiler_excludes_identifiers(tmp_path):
    profile = (
        "Hardware:\n\n"
        "    Hardware Overview:\n\n"
        "      Model Name: MacBook Pro\n"
        "      System Firmware Version: 13822.1.2\n"
        "      OS Loader Version: 13822.1.1\n"
        "      Serial Number (system): C02FAKE12345\n"
        "      Hardware UUID: 11111111-2222-3333-4444-555555555555\n"
        "      Provisioning UDID: 00008120-0011223344556677\n"
    )
    meta, raw_text = _run_macos(tmp_path, f"printf '%s' {shlex.quote(profile)}")
    assert meta["firmware"] == "13822.1.2"
    for forbidden in ("C02FAKE12345", "11111111-2222-3333-4444-555555555555", "00008120-0011223344556677"):
        assert forbidden not in raw_text


def test_macos_runner_firmware_falls_back_to_os_loader_version(tmp_path):
    profile = "      OS Loader Version: 13822.1.2\n"
    meta, _ = _run_macos(tmp_path, f"printf '%s' {shlex.quote(profile)}")
    assert meta["firmware"] == "13822.1.2"


def test_macos_runner_firmware_preserves_colon_in_value(tmp_path):
    profile = (
        "Hardware:\n\n"
        "    Hardware Overview:\n\n"
        "      Model Name: MacBook Pro\n"
        "      System Firmware Version: 20457.80.49: rev 1\n"
        "      OS Loader Version: 20457.80.49: loader 1\n"
        "      Serial Number (system): C02FAKE12345\n"
        "      Hardware UUID: 11111111-2222-3333-4444-555555555555\n"
        "      Provisioning UDID: 00008120-0011223344556677\n"
    )
    meta, raw_text = _run_macos(tmp_path, f"printf '%s' {shlex.quote(profile)}")
    assert meta["firmware"] == "20457.80.49: rev 1"
    for forbidden in ("C02FAKE12345", "11111111-2222-3333-4444-555555555555", "00008120-0011223344556677"):
        assert forbidden not in raw_text


def test_macos_runner_os_loader_preserves_colon_in_value(tmp_path):
    profile = (
        "      OS Loader Version: 20457.80.49: rev 1\n"
        "      Serial Number (system): C02FAKE12345\n"
        "      Hardware UUID: 11111111-2222-3333-4444-555555555555\n"
    )
    meta, raw_text = _run_macos(tmp_path, f"printf '%s' {shlex.quote(profile)}")
    assert meta["firmware"] == "20457.80.49: rev 1"
    for forbidden in ("C02FAKE12345", "11111111-2222-3333-4444-555555555555"):
        assert forbidden not in raw_text


def test_macos_runner_firmware_null_when_unavailable(tmp_path):
    meta, _ = _run_macos(tmp_path, "exit 1")
    assert meta["firmware"] is None


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS system_profiler")
def test_macos_runner_firmware_live_host(tmp_path):
    meta, _ = _run_macos(tmp_path, profiler_stub=None)
    fw = meta["firmware"]
    assert isinstance(fw, str) and fw != ""
    assert re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]{0,39}", fw), f"unexpected firmware string: {fw!r}"
    assert not re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", fw)
