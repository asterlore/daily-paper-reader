"""Persist author-declared arXiv acceptance candidates with original DPR scores.

Uses existing Step 4 shortlisted metadata, never makes extra model/API requests.
"""
from __future__ import annotations
import math
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping

DECLARED_STATUSES = {"accepted_claim", "published_claim"}

def build_accepted_candidates_report(
    papers: List[Dict[str, Any]],
    scored_papers: List[Dict[str, Any]],
    results_by_mode: Mapping[str, Dict[str, Any]],
    *,
    run_date: str,
    acceptance_mode: str,
    canonical_paper_id: Callable[[str], str],
) -> Dict[str, Any]:
    """List every Step-4 paper marked as author accepted/published, including unscored.

    Step 4 only adds the acceptance field to the reranker-shortlisted candidates.
    """
    scores: Dict[str, float] = {}
    for item in scored_papers:
        pid = str(item.get("id") or "").strip()
        if not pid:
            continue
        try:
            value = float(item["llm_score"])
            if math.isfinite(value):
                scores[pid] = value
        except (TypeError, ValueError, KeyError, OverflowError):
            pass

    selected: Dict[str, Dict[str, str]] = {}
    for mode, result in results_by_mode.items():
        for section, field in (("deep", "deep_dive"), ("quick", "quick_skim")):
            for paper in result.get(field) or []:
                pid = str(paper.get("id") or paper.get("paper_id") or "").strip()
                if not pid:
                    continue
                key = canonical_paper_id(pid) or pid
                selected.setdefault(key, {})[mode] = section

    rows: List[Dict[str, Any]] = []
    for paper in papers:
        if str(paper.get("source") or "arxiv").strip().lower() != "arxiv":
            continue
        claim = paper.get("acceptance")
        if not isinstance(claim, dict) or claim.get("status") not in DECLARED_STATUSES:
            continue
        pid = str(paper.get("id") or "").strip()
        if not pid:
            continue
        canonical = canonical_paper_id(pid) or pid
        score = scores.get(pid)
        modes = selected.get(canonical, {})
        rows.append({
            "arxiv_id": pid,
            "title": str(paper.get("title") or "").strip(),
            "arxiv_url": "https://arxiv.org/abs/" + canonical,
            "dpr_score": score,
            "score_status": "scored" if score is not None else "not_scored",
            "acceptance_status": str(claim.get("status") or ""),
            "venue_type": str(claim.get("venue_type") or "unspecified"),
            "evidence": str(claim.get("evidence") or ""),
            "evidence_source": str(claim.get("evidence_source") or ""),
            "verification": "author_claim_only",
            "recommended": bool(modes),
            "recommended_modes": dict(modes),
        })
    rows.sort(key=lambda p: (
        p["dpr_score"] is None,
        -(p["dpr_score"] if p["dpr_score"] is not None else 0),
        p["arxiv_id"],
    ))
    scored = sum(p["dpr_score"] is not None for p in rows)
    return {
        "date": run_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "acceptance_mode": acceptance_mode,
        "verification": "author_claim_only",
        "scope": "Step 4 shortlisted arXiv papers with author acceptance/publication declarations",
        "count": len(rows),
        "scored_count": scored,
        "not_scored_count": len(rows) - scored,
        "recommended_count": sum(p["recommended"] for p in rows),
        "papers": rows,
    }
