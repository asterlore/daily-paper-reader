"""Ollama embedding adapter contracts; tests never need a running Ollama."""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_loader import OllamaSentenceTransformer, load_sentence_transformer
from filter import encode_queries


def load_embedding_module():
    spec = importlib.util.spec_from_file_location(
        "dpr_ollama_embedding_test", ROOT / "src" / "2.2.retrieval_papers_embedding.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class OllamaAdapterTest(unittest.TestCase):
    @patch("model_loader.requests.post")
    def test_batches_normalizes_and_uses_ollama_payload(self, post):
        post.side_effect = [
            Mock(json=lambda: {"embeddings": [[3, 4], [0, 5]]}),
            Mock(json=lambda: {"embeddings": [[5, 12]]}),
        ]
        model = OllamaSentenceTransformer(
            model_name="ollama/bge-m3:latest", endpoint="http://localhost:11434"
        )
        vec = model.encode(["a", "b", "c"], batch_size=2)
        self.assertEqual(vec.shape, (3, 2))
        np.testing.assert_allclose(vec[0], [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(vec[2], [5 / 13, 12 / 13], atol=1e-6)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["model"], "bge-m3:latest")
        self.assertEqual(post.call_args_list[0].kwargs["json"]["input"], ["a", "b"])
        self.assertEqual(post.call_args_list[1].kwargs["json"]["input"], ["c"])
        self.assertEqual(post.call_args_list[0].args[0], "http://localhost:11434/api/embed")

    @patch("model_loader.requests.post")
    def test_queries_not_e5_prefixed_and_passages_not_e5_prefixed(self, post):
        post.return_value = Mock(json=lambda: {"embeddings": [[0.0, 1.0]]})
        model = OllamaSentenceTransformer()
        vec = encode_queries(model, ["gene expression encoder"])
        self.assertEqual(vec.shape, (1, 2))
        self.assertEqual(post.call_args.kwargs["json"]["input"], ["gene expression encoder"])
        model.encode(["passage: Title: Paper A Abstract: Gene expression"])
        self.assertEqual(
            post.call_args.kwargs["json"]["input"],
            ["Title: Paper A Abstract: Gene expression"],
        )

    @patch("model_loader.requests.post")
    def test_shape_mismatch_is_rejected(self, post):
        post.return_value = Mock(json=lambda: {"embeddings": [[1.0, 2.0]]})
        model = OllamaSentenceTransformer()
        with self.assertRaisesRegex(RuntimeError, "shape"):
            model.encode(["a", "b"], batch_size=2)

    @patch("model_loader.requests.post")
    def test_dimensions_must_match_across_batches(self, post):
        post.side_effect = [
            Mock(json=lambda: {"embeddings": [[1, 2]]}),
            Mock(json=lambda: {"embeddings": [[1, 2, 3]]}),
        ]
        with self.assertRaisesRegex(RuntimeError, "dimensions changed"):
            OllamaSentenceTransformer().encode(["a", "b"], batch_size=1)

    @patch("model_loader.requests.post")
    def test_ollama_does_not_fallback_to_remote(self, post):
        post.side_effect = ConnectionError("ollama not running")
        with self.assertRaisesRegex(RuntimeError, "Check 'ollama ps'"):
            OllamaSentenceTransformer().encode(["a"])

    def test_loader_is_opt_in_even_with_remote_only_flag(self):
        with patch.dict(os.environ, {"DPR_MODELS_REMOTE_ONLY": "1"}, clear=False):
            model = load_sentence_transformer("ollama/bge-m3:latest", device="cpu")
        self.assertIsInstance(model, OllamaSentenceTransformer)

    def test_query_cache_preserves_bge_small_and_uses_ollama_model_hash(self):
        module = load_embedding_module()
        profile = {
            "keywords": [{"keyword": "representation", "query": "cell encoder",
                          "embedding_cache": {
                              "model": "BAAI/bge-small-en-v1.5",
                              "prefixed_text": "query: cell encoder",
                              "embedding_json": "[0.1,0.2,0.3]",
                          }}]
        }
        config = {"subscriptions": {"intent_profiles": [profile]}}
        query = {
            "query_text": "cell encoder",
            "embedding_cache": profile["keywords"][0]["embedding_cache"],
            "cache_ref": {"profile_index": 0, "item_kind": "keywords", "item_index": 0},
        }

        class FakeOllama:
            query_prefix = ""

            def encode(self, texts, **kwargs):
                self.last_texts = texts
                return np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        model = FakeOllama()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(module, "save_config_with_embedding_cache") as save:
                stats = module.hydrate_query_embeddings_from_config(
                    config=config, queries=[query], model_name="ollama/bge-m3:latest",
                    model_provider=lambda: model, batch_size=16, max_length=None,
                    config_path=str(Path(tmp) / "config.yaml"),
                )
                save.assert_not_called()
        self.assertEqual(stats["hits"], 0)
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["written"], 0)
        self.assertEqual(model.last_texts, ["cell encoder"])
        self.assertEqual(query["query_embedding"].shape, (4,))
        self.assertEqual(profile["keywords"][0]["embedding_cache"]["model"], "BAAI/bge-small-en-v1.5")


if __name__ == "__main__":
    unittest.main()
