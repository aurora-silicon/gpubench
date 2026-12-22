#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Opt-in uploader for gpubench records to Aurora Silicon telemetry.

Nothing is uploaded automatically. Users invoke this tool directly (or pass
--upload to tools/bench.sh), inspect the summary, and confirm before any
network request is sent. Hostnames and local home/user paths are stripped
from metadata before upload.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_TELEMETRY_URL = "https://telemetry.aurorasilicon.org/v1/events"
MAX_PAYLOAD_BYTES = 1024 * 1024  # 1 MiB uncompressed server limit
HTTP_TIMEOUT_S = 15.0

_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s:;,\"']+")
_LOCAL_DOMAIN_RE = re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.local\b")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "Refusing HTTP redirect during telemetry upload",
            headers,
            fp,
        )


def _sanitize_text(text: str) -> str:
    text = _HOME_PATH_RE.sub("<home>", text)
    text = _LOCAL_DOMAIN_RE.sub("<host>.local", text)
    return text


def _sanitize_tree(value: object) -> object:
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, list):
        return [_sanitize_tree(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_tree(v) for k, v in value.items()}
    return value


def _is_computer_name(device: str, host: object) -> bool:
    """The runners name the device after the computer unless --device is given."""
    if not isinstance(host, str) or not host.strip():
        return False
    host = host.strip().lower()
    return device.lower() in (host, host.split(".")[0])


def sanitize_meta(raw_meta: dict[str, object]) -> dict[str, object]:
    """Strip hostnames and local user paths while keeping hardware/driver facts."""
    meta = copy.deepcopy(raw_meta)
    device = meta.get("device")
    if isinstance(device, str) and device.strip():
        device = device.strip()
        if _is_computer_name(device, meta.get("host")):
            gpu = meta.get("gpu")
            name = gpu.get("name") if isinstance(gpu, dict) else None
            device = name if isinstance(name, str) and name.strip() else "unknown"
            meta["device"] = device
        meta["host"] = device
    else:
        meta.pop("host", None)

    runner = meta.get("runner")
    if isinstance(runner, dict):
        env = runner.get("env")
        if isinstance(env, dict):
            cleaned_env: dict[str, str] = {}
            for key, val in env.items():
                if not isinstance(val, str):
                    continue
                # Keep driver overrides/flags, strip full local paths.
                if "/" in val and key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
                    parts = [Path(p).name if "/" in p else p for p in val.split(":")]
                    cleaned_env[key] = ":".join(parts)
                else:
                    cleaned_env[key] = _sanitize_text(val)
            runner["env"] = cleaned_env

    # Remove raw powermetrics dumps if embedded in notes or state blobs only if huge;
    # standard state_before/state_after are small thermal/clock strings without PII.
    return _sanitize_tree(meta)  # type: ignore[return-value]


def load_record(record_dir: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    meta_path = record_dir / "meta.json"
    results_path = record_dir / "results.jsonl"
    if not meta_path.is_file():
        raise ValueError(f"missing meta.json in {record_dir}")
    if not results_path.is_file():
        raise ValueError(f"missing results.jsonl in {record_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"meta.json in {record_dir} must be a JSON object")

    results: list[dict[str, object]] = []
    for lineno, line in enumerate(
        results_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"results.jsonl:{lineno} in {record_dir} is not an object")
        results.append(row)

    return meta, results


def summarize_results(results: list[dict[str, object]]) -> dict[str, int]:
    ok = 0
    skip = 0
    fail = 0
    for row in results:
        status = row.get("status")
        if status == "ok":
            ok += 1
        elif status == "skip":
            skip += 1
        else:
            fail += 1
    return {"total": len(results), "ok": ok, "skip": skip, "fail": fail}


def _strip_samples(results: list[dict[str, object]]) -> list[dict[str, object]]:
    compact: list[dict[str, object]] = []
    for row in results:
        item = copy.deepcopy(row)
        metrics = item.get("metrics")
        if isinstance(metrics, dict):
            for metric_val in metrics.values():
                if isinstance(metric_val, dict):
                    metric_val.pop("samples", None)
        compact.append(item)
    return compact


def build_event(
    record_dir: Path,
    summary_only: bool = False,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> tuple[dict[str, object], bytes, bool]:
    """Build a sanitized POST /v1/events payload bounded to max_bytes.

    Returns (event_dict, encoded_json_bytes, compacted_bool).
    """
    raw_meta, results = load_record(record_dir)
    meta = sanitize_meta(raw_meta)
    results = [_sanitize_tree(row) for row in results]  # type: ignore[misc]
    summary = summarize_results(results)

    driver = meta.get("driver")
    api = driver.get("api") if isinstance(driver, dict) else None
    data: dict[str, object] = {
        "device": meta.get("device") or "unknown",
        "os": meta.get("os") or "unknown",
        "api": api or "unknown",
        "meta": meta,
        "summary": summary,
    }
    if not summary_only:
        data["results"] = results

    event: dict[str, object] = {
        "type": "gpubench",
        "schema_version": 1,
        "source": "gpubench/upload",
        "data": data,
    }
    encoded = json.dumps(event, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    compacted = False

    if len(encoded) > max_bytes and not summary_only:
        data["results"] = _strip_samples(results)
        data["results_compacted"] = True
        encoded = json.dumps(event, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        compacted = True

    if len(encoded) > max_bytes:
        raise ValueError(
            f"payload for {record_dir} is {len(encoded)} bytes, exceeding {max_bytes} bytes; "
            "re-run with --summary-only"
        )

    return event, encoded, compacted


def resolve_last_records(out_root: Path) -> list[Path]:
    list_file = out_root / "last-bench.txt"
    if not list_file.is_file():
        raise ValueError(f"no {list_file} found; run tools/bench.sh first or pass record paths")
    records: list[Path] = []
    for raw_line in list_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        rel = parts[1].strip()
        path = Path(rel) if os.path.isabs(rel) else (out_root / rel)
        records.append(path)
    if not records:
        raise ValueError(f"{list_file} contains no record paths")
    return records


def validate_endpoint_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.netloc:
        return url
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        return url
    raise ValueError(f"telemetry URL must use https:// (got {url!r})")


def post_event(url: str, encoded_json: bytes, timeout: float = HTTP_TIMEOUT_S) -> dict[str, object]:
    validate_endpoint_url(url)
    compressed = gzip.compress(encoded_json)
    req = urllib.request.Request(
        url,
        data=compressed,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Content-Encoding": "gzip",
            "Accept": "application/json",
            "User-Agent": "gpubench-upload/1",
        },
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body) if body.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"network error: {exc.reason}") from None


def confirm_upload(prompt: str) -> bool:
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1] / "records"
    parser = argparse.ArgumentParser(
        description="Optionally upload sanitized gpubench records to Aurora Silicon telemetry.",
    )
    parser.add_argument(
        "records",
        nargs="*",
        type=Path,
        help="Path(s) to record directories containing meta.json and results.jsonl",
    )
    parser.add_argument(
        "--last",
        action="store_true",
        help="Upload records listed in <out-root>/last-bench.txt from the last tools/bench.sh run",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=default_root,
        help=f"Records root directory for --last (default: {default_root})",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("AURORA_TELEMETRY_URL", DEFAULT_TELEMETRY_URL),
        help=f"Telemetry ingest URL (default: {DEFAULT_TELEMETRY_URL})",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Upload sanitized metadata and pass/skip/fail counts without individual result rows",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and print payload summary without uploading anything",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="With --dry-run, print the exact JSON payload(s) to stdout",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt (explicit opt-in)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=HTTP_TIMEOUT_S,
        help=f"HTTP timeout in seconds (default: {HTTP_TIMEOUT_S})",
    )
    args = parser.parse_args(argv)
    if not args.records and not args.last:
        parser.error("pass one or more record directories, or --last")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    try:
        target_dirs = list(args.records)
        if args.last:
            target_dirs.extend(resolve_last_records(args.out_root))
        validate_endpoint_url(args.url)
    except ValueError as exc:
        print(f"upload.py: {exc}", file=sys.stderr)
        return 2

    prepared: list[tuple[Path, dict[str, object], bytes, bool]] = []
    for rec_dir in target_dirs:
        try:
            event, encoded, compacted = build_event(
                rec_dir,
                summary_only=args.summary_only,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"upload.py: {rec_dir}: {exc}", file=sys.stderr)
            return 2
        prepared.append((rec_dir, event, encoded, compacted))

    print(f"Telemetry endpoint: {args.url}")
    print("Privacy: hostnames and local home paths are stripped; no automatic uploads.")
    for rec_dir, event, encoded, compacted in prepared:
        data = event["data"]
        assert isinstance(data, dict)
        summary = data["summary"]
        assert isinstance(summary, dict)
        gz_len = len(gzip.compress(encoded))
        note = " [samples stripped]" if compacted else (" [summary only]" if args.summary_only else "")
        print(
            f"  - {rec_dir}: device={data['device']} os={data['os']} api={data['api']} "
            f"rows={summary['total']} (ok={summary['ok']} skip={summary['skip']} fail={summary['fail']}) "
            f"size={len(encoded)}B (gzip {gz_len}B){note}"
        )

    if args.dry_run:
        if args.print_json:
            for _, event, _, _ in prepared:
                print(json.dumps(event, indent=2, ensure_ascii=False))
        print("Dry run complete; nothing was uploaded.")
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            print(
                "upload.py: refusing to upload non-interactively without --yes",
                file=sys.stderr,
            )
            return 2
        if not confirm_upload(
            f"Upload {len(prepared)} record(s) to {args.url}? [y/N] "
        ):
            print("Upload cancelled.")
            return 0

    for rec_dir, _, encoded, _ in prepared:
        try:
            reply = post_event(args.url, encoded, timeout=args.timeout)
        except RuntimeError as exc:
            print(f"upload.py: failed uploading {rec_dir}: {exc}", file=sys.stderr)
            return 1
        event_id = reply.get("id", "ok")
        print(f"Uploaded {rec_dir} -> id={event_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
