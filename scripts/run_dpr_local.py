#!/usr/bin/env python3
"""Run the full DPR 1–30 day pipeline on this computer with local Ollama BGE-M3.

Requires standard DPR dependencies for the full pipeline, but --check-only and
--dry-run use only the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "src" / "main.py"
MODEL = "ollama/bge-m3:latest"


def load_local_env(path: Path, env: dict[str, str]) -> int:
    """Load KEY=VALUE pairs; never execute .env contents or override shell vars."""
    if not path.is_file():
        return 0
    count = 0
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z_0-9]*)\s*=\s*(.*)", line)
        if not match:
            continue
        key, value = match.groups()
        value = value.strip()
        if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
            value = value[1:-1]
        if key not in env:
            env[key] = value
            count += 1
    return count


def validate_local_url(url: str) -> str:
    """Keep this simple launcher local-only. No publicly reachable Ollama."""
    address = urlsplit(url.rstrip("/"))
    if (address.scheme != "http" or address.hostname not in {"localhost", "127.0.0.1", "::1"}
            or address.username or address.password or address.query or address.fragment
            or address.path not in ("", "/") or address.port != 11434):
        raise ValueError("Only a local Ollama origin is allowed, e.g. http://localhost:11434")
    return url.rstrip("/")


def preflight_ollama(url: str, *, timeout: int = 90) -> int:
    data = json.dumps({
        "model": "bge-m3:latest",
        "input": ["single-cell perturbation", "gene expression decoder"],
        "keep_alive": "10m",
    }).encode("utf-8")
    request = Request(
        url + "/api/embed",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # Do not accidentally route localhost through a globally configured proxy.
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as result:
            values = json.load(result).get("embeddings")
    except Exception as exc:
        raise RuntimeError(
            "Cannot reach Ollama BGE-M3 on this PC. Run 'ollama ps', "
            "check that bge-m3:latest is installed and Ollama is running."
        ) from exc
    if (not isinstance(values, list) or len(values) != 2
            or any(not isinstance(v, list) or len(v) != 1024 for v in values)):
        raise RuntimeError("Ollama returned an unexpected embedding shape (expected 2 x 1024)")
    print("[OK] Local Ollama BGE-M3: 2 vectors x 1024 dimensions")
    return 1024


def build_main_command(
    *, python: str, days: int, start: str, end: str, profile: str,
    mode: str, acceptance: str, batch: int, shards: bool, url: str,
) -> list[str]:
    command = [
        python, str(MAIN),
        "--embedding-provider", "ollama",
        "--embedding-model", MODEL,
        "--ollama-url", url,
        "--embedding-batch-size", str(batch),
        "--fetch-mode", mode,
        "--acceptance-mode", acceptance,
        "--fetch-ignore-seen",
    ]
    if start:
        command += ["--start-date", start, "--end-date", end]
    else:
        command += ["--fetch-days", str(days)]
    if profile.strip():
        command += ["--profile-tag", profile.strip()]
    if shards and days > 10:
        command += ["--time-shard-retrieval"]
    return command


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, default=10, help="Most recent N days; 1-30, default 10")
    p.add_argument("--start-date", default="", help="Historical UTC start YYYY-MM-DD")
    p.add_argument("--end-date", default="", help="Historical UTC end YYYY-MM-DD (inclusive)")
    p.add_argument("--profile-tag", default="en-de", help="Profile tag; empty string selects all")
    p.add_argument("--mode", choices=("auto", "standard", "skims"), default="auto")
    p.add_argument("--acceptance-mode", choices=("all", "accepted_only"), default="all")
    p.add_argument("--time-shards", action="store_true", help="Independently rerank each 10-day window")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--check-only", action="store_true", help="Only test local Ollama; no paper fetch/API calls")
    p.add_argument("--dry-run", action="store_true", help="Print command; don't contact services")
    p.add_argument("--log-file", type=Path, default=None, help="Optional local execution log path")
    args = p.parse_args(argv)

    if not 1 <= args.days <= 30:
        p.error("--days must be 1-30 for the local Ollama pipeline")
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    if bool(args.start_date) != bool(args.end_date):
        p.error("--start-date and --end-date must be provided together")
    if args.start_date:
        try:
            start, end = date.fromisoformat(args.start_date), date.fromisoformat(args.end_date)
        except ValueError:
            p.error("Historical dates must use YYYY-MM-DD")
        if start > end or end > datetime.now(timezone.utc).date():
            p.error("Invalid historical UTC date range")
        args.days = (end - start).days + 1
        if args.days > 30:
            p.error("Historical runs can span at most 30 inclusive days")
    try:
        args.ollama_url = validate_local_url(args.ollama_url)
    except ValueError as exc:
        p.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    command = build_main_command(
        python=sys.executable, days=args.days, start=args.start_date, end=args.end_date,
        profile=args.profile_tag, mode=args.mode, acceptance=args.acceptance_mode,
        batch=args.batch_size, shards=args.time_shards, url=args.ollama_url,
    )
    if args.dry_run:
        print("DPR main command (not executed):")
        print(subprocess.list2cmdline(command))
        return 0

    if not MAIN.is_file() or not (ROOT / "config.yaml").is_file():
        raise RuntimeError("Run from a complete DPR repository checkout (src/main.py and config.yaml required)")
    env = os.environ.copy()
    loaded = load_local_env(ROOT / ".env", env)
    if loaded:
        print(f"[INFO] Loaded {loaded} values from local .env (never committed or printed)")
    # Ensure local HTTP to Ollama bypasses any system/proxy tunnel configuration.
    for name in ("NO_PROXY", "no_proxy"):
        prior = env.get(name, "")
        parts = ["localhost", "127.0.0.1", "::1"]
        env[name] = ",".join(filter(None, [prior, *parts]))
    env["PYTHONIOENCODING"] = "utf-8"
    preflight_ollama(args.ollama_url)
    if args.check_only:
        return 0

    if args.time_shards and args.days <= 10:
        print("[INFO] <=10 days: independent 10-day slicing is not needed")
    if not (env.get("DEEPSEEK_API_KEY") or env.get("LLM_PRIMARY_API_KEY")):
        print("[WARN] No DeepSeek/LLM primary key detected in environment or .env; Step 4 may fail")
    print(f"[INFO] Local DPR: days={args.days} profile={args.profile_tag or 'all'} "
          f"mode={args.mode} shards={args.time_shards and args.days > 10} batch={args.batch_size}")
    print("[INFO] This is a LOCAL run. Reports are created here, not automatically pushed to GitHub.")
    print("[INFO] Starting pipeline:", subprocess.list2cmdline(command), flush=True)

    if args.log_file is None:
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode

    log_path = args.log_file if args.log_file.is_absolute() else ROOT / args.log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        with subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
            return process.wait()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
