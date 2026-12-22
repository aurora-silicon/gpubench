# SPDX-License-Identifier: GPL-2.0-only
"""Tests for tools/upload.py."""

from __future__ import annotations

import gzip
import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import upload  # noqa: E402


def _write_record(rec_dir: Path, results: list[dict[str, object]] | None = None) -> None:
    rec_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "gpubench-record/1",
        "device": "m5-pro",
        "os": "linux",
        "kernel": "7.3.0-aurora",
        "host": "alice-secret-macbook.local",
        "driver": {"api": "vulkan", "device_name": "Apple M5 Pro"},
        "runner": {
            "chunks": "core-a",
            "env": {
                "VK_DRIVER_FILES": "/home/alice/build/mesa/share/vulkan/icd.d/asahi_icd.json",
                "MESA_LOG_FILE": "/Users/alice/tmp/mesa.log",
            },
            "duration_s": 12,
        },
        "notes": "built in /home/alice/src on alice-mbp.local",
    }
    (rec_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    rows = results if results is not None else [
        {
            "schema": "gpubench-result/1",
            "lane": "suite",
            "test": "submit.empty",
            "status": "ok",
            "metrics": {"us_per_submit": {"median": 12.5, "samples": [12.1, 12.5, 12.9]}},
        },
        {
            "schema": "gpubench-result/1",
            "lane": "suite",
            "test": "rt.pipe",
            "status": "skip",
        },
    ]
    (rec_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


class UploadTests(unittest.TestCase):
    def test_sanitize_strips_host_and_home_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "rec"
            _write_record(rec)
            event, encoded, compacted = upload.build_event(rec)
            self.assertFalse(compacted)
            text = encoded.decode("utf-8")
            self.assertNotIn("alice-secret-macbook", text)
            self.assertNotIn("/home/alice", text)
            self.assertNotIn("/Users/alice", text)
            self.assertNotIn("alice-mbp.local", text)
            data = event["data"]
            assert isinstance(data, dict)
            self.assertEqual(data["device"], "m5-pro")
            self.assertEqual(data["os"], "linux")
            self.assertEqual(data["api"], "vulkan")
            self.assertEqual(data["summary"], {"total": 2, "ok": 1, "skip": 1, "fail": 0})
            meta = data["meta"]
            assert isinstance(meta, dict)
            self.assertEqual(meta["host"], "m5-pro")
            env = meta["runner"]["env"]
            self.assertEqual(env["VK_DRIVER_FILES"], "asahi_icd.json")
            self.assertEqual(env["MESA_LOG_FILE"], "<home>/tmp/mesa.log")

    def test_default_device_name_is_not_the_computer_name(self) -> None:
        for device, host in (
            ("Alices-MacBook-Pro", "Alices-MacBook-Pro.local"),
            ("alice-mbp", "alice-mbp"),
            ("alice-mbp.lan", "alice-mbp.lan"),
        ):
            for gpu, expected in (({"name": "Apple M5 Pro"}, "Apple M5 Pro"), (None, "unknown")):
                with self.subTest(device=device, gpu=gpu), tempfile.TemporaryDirectory() as tmp:
                    rec = Path(tmp) / "rec"
                    _write_record(rec)
                    path = rec / "meta.json"
                    meta = json.loads(path.read_text(encoding="utf-8"))
                    meta.update(device=device, host=host, gpu=gpu)
                    path.write_text(json.dumps(meta), encoding="utf-8")
                    event, encoded, _ = upload.build_event(rec)
                    self.assertNotIn("alice-mbp.lan", encoded.decode("utf-8"))
                    data = event["data"]
                    assert isinstance(data, dict)
                    self.assertEqual(data["device"], expected)
                    self.assertEqual(data["meta"]["device"], expected)
                    self.assertEqual(data["meta"]["host"], expected)

    def test_result_rows_have_no_home_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "rec"
            _write_record(rec, results=[
                {"test": "t", "status": "fail", "error": "cannot open /home/alice/src/t.spv"}])
            _, encoded, _ = upload.build_event(rec)
            self.assertNotIn("alice/src", encoded.decode("utf-8"))

    def test_compacts_samples_when_exceeding_max_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "rec"
            big_rows = [
                {
                    "test": f"t{i}",
                    "status": "ok",
                    "metrics": {"m": {"median": 1.0, "samples": [1.12345] * 200}},
                }
                for i in range(10)
            ]
            _write_record(rec, results=big_rows)
            event, encoded, compacted = upload.build_event(rec, max_bytes=4096)
            self.assertTrue(compacted)
            self.assertLessEqual(len(encoded), 4096)
            data = event["data"]
            assert isinstance(data, dict)
            self.assertTrue(data["results_compacted"])
            for row in data["results"]:
                self.assertNotIn("samples", row["metrics"]["m"])

    def test_rejects_non_https_remote_url(self) -> None:
        with self.assertRaises(ValueError):
            upload.validate_endpoint_url("http://example.com/v1/events")
        upload.validate_endpoint_url("https://telemetry.aurorasilicon.org/v1/events")
        upload.validate_endpoint_url("http://127.0.0.1:8787/v1/events")

    def test_dry_run_and_non_tty_refusal_and_mock_upload(self) -> None:
        received: list[dict[str, object]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                if self.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                received.append(json.loads(raw.decode("utf-8")))
                body = json.dumps({"ok": True, "id": "test-id-123"}).encode("utf-8")
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_root = Path(tmp) / "records"
                rec = out_root / "m5-pro" / "linux" / "run1"
                _write_record(rec)
                (out_root / "last-bench.txt").write_text(
                    "vk m5-pro/linux/run1\n", encoding="utf-8"
                )
                script = TOOLS_DIR / "upload.py"
                url = f"http://127.0.0.1:{port}/v1/events"

                # Dry run sends nothing.
                dry = subprocess.run(
                    [sys.executable, str(script), "--last", "--out-root", str(out_root), "--url", url, "--dry-run"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn("Dry run complete", dry.stdout)
                self.assertEqual(len(received), 0)

                # Non-TTY without --yes refuses to upload.
                refused = subprocess.run(
                    [sys.executable, str(script), "--last", "--out-root", str(out_root), "--url", url],
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                )
                self.assertEqual(refused.returncode, 2)
                self.assertEqual(len(received), 0)

                # Explicit --yes uploads gzip-compressed event.
                ok = subprocess.run(
                    [sys.executable, str(script), "--last", "--out-root", str(out_root), "--url", url, "--yes"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn("id=test-id-123", ok.stdout)
                self.assertEqual(len(received), 1)
                self.assertEqual(received[0]["type"], "gpubench")
                self.assertEqual(received[0]["schema_version"], 1)
                self.assertEqual(received[0]["source"], "gpubench/upload")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
