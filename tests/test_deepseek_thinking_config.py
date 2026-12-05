"""Non-thinking mode must be explicit for DPR's DeepSeek API calls."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm import DeepSeekClient


class DeepSeekThinkingModeTests(unittest.TestCase):
    def test_default_disabled(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DPR_DEEPSEEK_THINKING", None)
            client = DeepSeekClient(api_key="dummy", model="deepseek-flash")
            self.assertEqual(client.kwargs["thinking"], {"type": "disabled"})

    def test_explicitly_disabled(self):
        with patch.dict(os.environ, {"DPR_DEEPSEEK_THINKING": "disabled"}):
            client = DeepSeekClient(api_key="dummy", model="deepseek-v4-pro")
            self.assertEqual(client.kwargs["thinking"], {"type": "disabled"})

    def test_explicit_opt_in(self):
        for value in ("enabled", "true", "1", "yes"):
            with self.subTest(value=value):
                with patch.dict(os.environ, {"DPR_DEEPSEEK_THINKING": value}):
                    client = DeepSeekClient(api_key="dummy", model="deepseek-flash")
                    self.assertEqual(client.kwargs["thinking"], {"type": "enabled"})

    def test_clients_can_override_per_request(self):
        with patch.dict(os.environ, {"DPR_DEEPSEEK_THINKING": "enabled"}):
            client = DeepSeekClient(api_key="dummy", model="deepseek-flash")
            client.kwargs["thinking"] = {"type": "disabled"}
            self.assertEqual(client.kwargs["thinking"], {"type": "disabled"})


if __name__ == "__main__":
    unittest.main()
