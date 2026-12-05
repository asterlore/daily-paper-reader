"""Local Windows DPR / Ollama launcher tests. No API, GPU or dependencies required."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    path = ROOT / "scripts" / "run_dpr_local.py"
    spec = importlib.util.spec_from_file_location("dpr_local_runner", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class LocalDprRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_runner()

    def test_default_uses_en_de_and_full_local_ollama(self):
        args = self.runner.parse_args([])
        self.assertEqual(args.profile_tag, "en-de")
        self.assertEqual(args.days, 10)
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.mode, "auto")
        command = self.runner.build_main_command(
            python="python", days=args.days, start="", end="",
            profile=args.profile_tag, mode=args.mode,
            acceptance=args.acceptance_mode, batch=args.batch_size,
            shards=False, url=args.ollama_url,
        )
        self.assertIn("--embedding-provider", command)
        self.assertIn("ollama", command)
        self.assertIn("ollama/bge-m3:latest", command)
        self.assertIn("--fetch-ignore-seen", command)
        self.assertIn("--profile-tag", command)
        self.assertIn("en-de", command)
        self.assertNotIn("--time-shard-retrieval", command)
        self.assertNotIn("--skip-fetch", command)

    def test_shard_option_applies_only_to_longer_windows(self):
        runner = self.runner
        base = dict(python="python", start="", end="", profile="en-de",
                    mode="auto", acceptance="all", batch=16,
                    shards=True, url="http://localhost:11434")
        self.assertNotIn("--time-shard-retrieval", runner.build_main_command(days=10, **base))
        self.assertIn("--time-shard-retrieval", runner.build_main_command(days=30, **base))

    def test_historical_range_is_inclusive(self):
        args = self.runner.parse_args(
            ["--start-date", "2026-09-01", "--end-date", "2026-09-30", "--time-shards"]
        )
        self.assertEqual(args.days, 30)
        command = self.runner.build_main_command(
            python="python", days=args.days, start=args.start_date, end=args.end_date,
            profile=args.profile_tag, mode=args.mode, acceptance=args.acceptance_mode,
            batch=args.batch_size, shards=args.time_shards, url=args.ollama_url,
        )
        self.assertIn("--start-date", command)
        self.assertIn("--end-date", command)
        self.assertNotIn("--fetch-days", command)
        self.assertIn("--time-shard-retrieval", command)

    def test_no_external_ollama_urls(self):
        runner = self.runner
        for url in ("http://evil.example:11434", "https://localhost:11434",
                    "http://127.0.0.1:8080", "http://localhost:11434/api/embed",
                    "http://localhost:11434?token=secret"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                runner.validate_local_url(url)
        self.assertEqual(runner.validate_local_url("http://localhost:11434"),
                         "http://localhost:11434")

    def test_invalid_dates_are_rejected(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            self.runner.parse_args(["--start-date", "2026-09-01"])
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            self.runner.parse_args(["--days", "31"])

    def test_local_dotenv_does_not_execute_or_override(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text(
                "# local config\nexport DEEPSEEK_API_KEY='secret-value'\n"
                "OLLAMA_TAG=bge-m3\nUNSAFE=$(touch /tmp/not-real)\n",
                encoding="utf-8",
            )
            env = {"DEEPSEEK_API_KEY": "already-from-shell"}
            count = self.runner.load_local_env(path, env)
            self.assertEqual(count, 2)
            self.assertEqual(env["DEEPSEEK_API_KEY"], "already-from-shell")
            self.assertEqual(env["OLLAMA_TAG"], "bge-m3")
            self.assertEqual(env["UNSAFE"], "$(touch /tmp/not-real)")

    def test_probe_validates_2_by_1024_shape(self):
        ok = io.BytesIO(json.dumps({"embeddings": [[0.0] * 1024] * 2}).encode())
        class FakeOpener:
            def open(self, request, timeout):
                self.request = request
                return ok
        fake = FakeOpener()
        with patch.object(self.runner, "build_opener", return_value=fake):
            with redirect_stdout(io.StringIO()):
                dim = self.runner.preflight_ollama("http://localhost:11434")
        self.assertEqual(dim, 1024)
        self.assertEqual(fake.request.full_url, "http://localhost:11434/api/embed")

    def test_dry_run_does_not_request_api(self):
        with patch.object(self.runner, "preflight_ollama", side_effect=AssertionError("network used")):
            out = io.StringIO()
            with redirect_stdout(out):
                result = self.runner.main(["--days", "30", "--time-shards", "--dry-run"])
        self.assertEqual(result, 0)
        self.assertIn("--time-shard-retrieval", out.getvalue())
        self.assertIn("ollama/bge-m3:latest", out.getvalue())

    def test_power_shell_wrapper_supports_setup_and_no_auto_push(self):
        wrapper = (ROOT / "scripts" / "run_dpr_local.ps1").read_text(encoding="utf-8")
        self.assertIn("[switch] $Setup", wrapper)
        self.assertIn("Scripts\\python.exe", wrapper)
        self.assertIn("--check-only", wrapper)
        self.assertIn("--time-shards", wrapper)
        self.assertNotIn("git push", wrapper.lower())


if __name__ == "__main__":
    unittest.main()
