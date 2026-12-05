"""Tests for optional 10-day independent retrieval and rerank unions."""
import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from time_sharded_retrieval import (
    split_date_windows, partition_raw_papers, merge_ranked_shards,
)


def _load_main():
    spec = importlib.util.spec_from_file_location("main_time_sharding", ROOT / "src" / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paper(pid, published):
    return {
        "id": pid, "title": "Title " + pid, "abstract": "Perturbation prediction",
        "published": published, "tags": ["query:en-de"],
        "comment": "Accepted at ICLR",
    }


def ranked(papers, items):
    return {
        "papers": papers,
        "global_candidate_ids": [p["id"] for p in papers],
        "queries": [
            {"type": "intent_query", "tag": "en-de", "paper_tag": "query:en-de",
             "query_text": "single cell perturbation decoder", "sim_scores": {},
             "ranked": [
                 {"paper_id": pid, "score": score, "star_rating": stars}
                 for pid, score, stars in items
             ]},
        ],
    }


class ShardingTests(unittest.TestCase):
    def test_windows_are_inclusive_and_nonoverlapping(self):
        x = split_date_windows(date(2026, 9, 1), date(2026, 9, 30))
        self.assertEqual(x, [
            (date(2026, 9, 1), date(2026, 9, 10)),
            (date(2026, 9, 11), date(2026, 9, 20)),
            (date(2026, 9, 21), date(2026, 9, 30)),
        ])
        self.assertEqual(split_date_windows(date(2026, 9, 1), date(2026, 9, 22))[-1],
                         (date(2026, 9, 21), date(2026, 9, 22)))

    def test_partition_no_missing_or_duplicate_papers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw.json"
            rows = [
                paper("a", "2026-09-01T01:02:03+00:00"),
                paper("b", "2026-09-10T23:59:59+00:00"),
                paper("c", "2026-09-11T00:00:00+00:00"),
                paper("d", "2026-09-21T12:00:00Z"),
                paper("missing", ""),
                paper("early", "2026-08-31T00:00:00Z"),
            ]
            raw.write_text(json.dumps(rows), encoding="utf-8")
            shards = partition_raw_papers(
                raw, start=date(2026, 9, 1), end=date(2026, 9, 30),
                shard_root=root / "shards",
            )
            self.assertEqual([s[3] for s in shards], [3, 1, 2])
            gathered = []
            for _, _, path, _ in shards:
                gathered.extend(x["id"] for x in json.loads(path.read_text()))
            self.assertCountEqual(gathered, [x["id"] for x in rows])

    def test_merge_keeps_all_independent_high_star_papers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slices = []
            payloads = [
                ranked([paper("2609.00001v1", "2026-09-01")],
                       [("2609.00001v1", 0.91, 5)]),
                ranked([paper("2609.00002v1", "2026-09-11"),
                        paper("2609.00001v2", "2026-09-12")],
                       [("2609.00002v1", 0.75, 4), ("2609.00001v2", 0.9, 5)]),
                ranked([paper("2609.00003v1", "2026-09-21")],
                       [("2609.00003v1", 0.65, 4)]),
            ]
            for i, data in enumerate(payloads):
                path = root / f"{i}.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                slices.append((date(2026, 9, i * 10 + 1),
                               date(2026, 9, i * 10 + 10), path))
            output = root / "merged.json"
            merged = merge_ranked_shards(
                slices, output, full_token="20260901-20260930"
            )
            self.assertTrue(output.exists())
            self.assertEqual(len(merged["papers"]), 3)
            self.assertEqual(merged["time_sharding"]["review_candidate_ids"], 3)
            self.assertEqual(
                {x["paper_id"] for x in merged["queries"][0]["ranked"]},
                {"2609.00001v2", "2609.00002v1", "2609.00003v1"},
            )
            self.assertEqual(
                [p for p in merged["papers"] if p["id"] == "2609.00001v2"][0]["title"],
                "Title 2609.00001v2",
            )

    def test_flag_preserves_original_pipeline_when_not_selected(self):
        main = _load_main()
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(main, "ROOT_DIR", tmp), patch.object(
                main, "SRC_DIR", str(Path(tmp) / "src")
            ), patch.object(main, "run_step", side_effect=lambda label, argv, env=None: calls.append(label)), patch.object(
                main, "resolve_run_date_token", return_value="20260901-20260930"
            ), patch.object(main, "resolve_sidebar_date_label", return_value=None), patch.object(
                sys, "argv", ["main.py", "--fetch-days", "30"]
            ), patch.dict("os.environ", {"DPR_TIME_SHARD_RETRIEVAL": ""}, clear=False):
                main.main()
        self.assertIn("Step 3 - Rerank", calls)
        self.assertFalse(any(label.startswith("Shard ") for label in calls))


if __name__ == "__main__":
    unittest.main()
