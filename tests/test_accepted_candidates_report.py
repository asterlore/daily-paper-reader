"""No-network tests for preserving all author-accepted DeepSeek candidates."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accepted_candidates_report import build_accepted_candidates_report

spec = importlib.util.spec_from_file_location("dpr_select_papers_audit", ROOT / "src" / "5.select_papers.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


def entry(pid, score=None, status="accepted_claim", source="arxiv"):
    paper = {
        "id": pid, "title": "Test " + pid, "source": source,
        "acceptance": {
            "status": status, "venue_type": "journal",
            "evidence": "Accepted for publication in Test Journal",
            "evidence_source": "comment",
        },
    }
    if score is not None:
        paper["llm_score"] = score
    return paper


class AcceptedCandidateReportTests(unittest.TestCase):
    def setUp(self):
        self.claims = [
            entry("2609.00001v1", 6),
            entry("2609.00002v1", 5, "published_claim"),
            entry("2609.00003v1", 7),
            entry("2609.00004v1"),
            entry("2609.00005v1", 8, status="not_declared"),
            entry("2609.00006v1", 9, source="pubmed"),
        ]
        self.scored = self.claims[:3] + self.claims[4:]

    def report(self, modes=None):
        return build_accepted_candidates_report(
            self.claims, self.scored, modes or {},
            run_date="20260901-20260920", acceptance_mode="all",
            canonical_paper_id=selector.canonical_paper_id,
        )

    def test_all_claims_including_low_scores_and_missing(self):
        report = self.report()
        self.assertEqual(report["count"], 4)
        self.assertEqual(report["scored_count"], 3)
        self.assertEqual(report["not_scored_count"], 1)
        self.assertEqual(
            [(v["arxiv_id"], v["dpr_score"]) for v in report["papers"]],
            [("2609.00003v1", 7.0), ("2609.00001v1", 6.0),
             ("2609.00002v1", 5.0), ("2609.00004v1", None)],
        )
        self.assertEqual(report["papers"][0]["verification"], "author_claim_only")

    def test_recommendations_by_mode_and_version(self):
        modes = {
            "skims": {"deep_dive": [], "quick_skim": [{"id": "2609.00003v2"}]},
            "standard": {"deep_dive": [{"id": "2609.00001v1"}], "quick_skim": []},
        }
        report = self.report(modes)
        by_id = {p["arxiv_id"]: p for p in report["papers"]}
        self.assertEqual(by_id["2609.00003v1"]["recommended_modes"], {"skims": "quick"})
        self.assertEqual(by_id["2609.00001v1"]["recommended_modes"], {"standard": "deep"})
        self.assertFalse(by_id["2609.00002v1"]["recommended"])
        self.assertEqual(report["recommended_count"], 2)

    def test_writes_both_surviving_locations(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            archive_dir = base / "archive" / "20260901-20260920" / "recommend"
            with patch.object(selector, "ROOT_DIR", str(base)), patch.object(
                selector, "TODAY_STR", "20260901-20260920"
            ):
                selector.save_accepted_candidates_inventory(
                    self.claims, self.scored, {"skims": {"deep_dive": [], "quick_skim": []}},
                    "all", str(archive_dir),
                )
            paths = [
                archive_dir / "accepted_candidates.json",
                base / "docs" / "20260901-20260920" / "accepted_candidates.json",
            ]
            self.assertTrue(all(p.exists() for p in paths))
            first = json.loads(paths[0].read_text())
            second = json.loads(paths[1].read_text())
            self.assertEqual(first, second)
            self.assertEqual(first["count"], 4)


if __name__ == "__main__":
    unittest.main()
