"""Static safety/regression checks for optional Tailscale Ollama Actions integration.

Does not require OAuth secrets, a running tailnet, or GitHub Actions itself.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "daily-paper-reader.yml"


class OptionalTailscaleActionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = WORKFLOW.read_text(encoding="utf-8")

    def test_new_option_is_opt_in(self):
        match = re.search(
            r"(?m)^      ollama_tailscale:\n(?:(?!^      \w).|\n)*?        default: false",
            self.workflow,
        )
        self.assertIsNotNone(match, "manual Ollama checkbox must be off by default")
        self.assertIn("runs-on: ubuntu-latest", self.workflow)
        self.assertIn('DPR_MODELS_REMOTE_ONLY: "1"', self.workflow)

    def test_private_tailscale_oauth_only(self):
        self.assertIn("tailscale/github-action@v4", self.workflow)
        self.assertIn("tags: tag:dpr-ci", self.workflow)
        self.assertIn("secrets.TS_OAUTH_CLIENT_ID", self.workflow)
        self.assertIn("secrets.TS_OAUTH_SECRET", self.workflow)
        self.assertIn("vars.DPR_OLLAMA_TAILSCALE_URL", self.workflow)
        self.assertIn('parts.scheme != "https"', self.workflow)
        self.assertIn('endswith(".ts.net")', self.workflow)
        self.assertNotIn("tailscale funnel", self.workflow.lower())

    def test_ollama_backend_is_selected_only_after_probe(self):
        self.assertIn("steps.ollama_config.outcome == 'success'", self.workflow)
        self.assertIn("steps.tailscale.outcome == 'success'", self.workflow)
        self.assertIn("steps.ollama_probe.outcome", self.workflow)
        self.assertIn("provider=remote", self.workflow)
        self.assertIn("provider=ollama", self.workflow)
        self.assertIn("EMBEDDING_BATCH_SIZE=16", self.workflow)
        self.assertIn("EMBEDDING_BATCH_SIZE=8", self.workflow)
        self.assertIn("--embedding-provider ollama", self.workflow)
        self.assertIn("--ollama-url", self.workflow)
        self.assertIn('"bge-m3:latest"', self.workflow)
        self.assertIn("len(embeddings[0]) != 1024", self.workflow)

    def test_long_range_rejected_in_ollama_mode(self):
        self.assertIn("Ollama/Tailscale mode supports 1-30 days only", self.workflow)
        self.assertIn("OLLAMA_REQUESTED", self.workflow)

    def test_legacy_mode_preserved(self):
        self.assertIn("python src/main.py", self.workflow)
        self.assertIn("args.embedding_provider", (ROOT / "src" / "main.py").read_text(encoding="utf-8"))
        self.assertIn('default: "en-de"', self.workflow)
        self.assertIn("time_shard_retrieval:", self.workflow)


if __name__ == "__main__":
    unittest.main()
