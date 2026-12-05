"""Merge independent 10-day retrieval/rerank windows for one DPR review.

Each shard is recalled and reranked against only its own dated paper pool.
The union (not another global Top K) is sent once to Step 4 / DeepSeek.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

_VERSION_RE = re.compile(r"v([0-9]+)$", re.I)


def split_date_windows(start: date, end: date, days: int = 10) -> List[Tuple[date, date]]:
    """Non-overlapping, inclusive UTC date slices; keep the final short slice."""
    if days < 1:
        raise ValueError("shard length must be positive")
    if end < start:
        raise ValueError("date range end precedes start")
    windows = []
    current = start
    while current <= end:
        finish = min(current + timedelta(days=days - 1), end)
        windows.append((current, finish))
        current = finish + timedelta(days=1)
    return windows


def shard_token(start: date, end: date) -> str:
    return f"{start:%Y%m%d}-{end:%Y%m%d}"


def partition_raw_papers(
    raw_path: str | Path,
    *,
    start: date,
    end: date,
    shard_root: str | Path,
    days: int = 10,
) -> List[Tuple[date, date, Path, int]]:
    """Partition the single fetched raw pool by UTC publication date."""
    with Path(raw_path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError("raw arXiv fetch output must be a paper list")
    windows = split_date_windows(start, end, days)
    buckets: List[List[Dict[str, Any]]] = [[] for _ in windows]
    unknown = 0
    out_of_range = 0
    for paper in raw:
        if not isinstance(paper, dict):
            continue
        stamp = str(paper.get("published") or "").strip()[:10]
        try:
            published = date.fromisoformat(stamp)
        except ValueError:
            published = None
        if published is None:
            unknown += 1
            index = len(windows) - 1
        elif published < start or published > end:
            out_of_range += 1
            index = 0 if published < start else len(windows) - 1
        else:
            index = (published - start).days // days
        buckets[index].append(paper)

    results = []
    for (first, last), rows in zip(windows, buckets):
        token = shard_token(first, last)
        output = Path(shard_root) / token / "raw" / f"arxiv_papers_{token}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        results.append((first, last, output, len(rows)))
    if unknown or out_of_range:
        print(f"[SHARDS] published-date fallbacks: missing={unknown}, outside_range={out_of_range}", flush=True)
    return results


def _canonical_id(value: str) -> str:
    return _VERSION_RE.sub("", str(value or "").strip())


def _version_number(value: str) -> int:
    match = _VERSION_RE.search(str(value or "").strip())
    return int(match.group(1)) if match else 0


def _query_key(query: Dict[str, Any]) -> Tuple[str, str, str, str]:
    return (
        str(query.get("type") or ""),
        str(query.get("tag") or ""),
        str(query.get("paper_tag") or ""),
        str(query.get("query_text") or query.get("rewrite") or ""),
    )


def merge_ranked_shards(
    shard_files: Iterable[Tuple[date, date, str | Path]],
    output_file: str | Path,
    *,
    full_token: str,
) -> Dict[str, Any]:
    """Union every shard's independently reranked candidates, preserving stars.

    Star ratings originate in each independent shard and are intentionally
    *not* normalized again across the full period. Across arXiv versions, use
    the latest version and the best candidate score. Step 4 keeps its original
    per-requirement scorer and threshold.
    """
    shards = list(shard_files)
    if not shards:
        raise ValueError("no shard results to merge")
    payloads = []
    for start, end, path in shards:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"invalid shard output {path}")
        payloads.append((start, end, data))

    # Pick the newest arXiv version once before remapping ranked IDs.
    preferred_id: Dict[str, str] = {}
    for _, _, payload in payloads:
        for paper in payload.get("papers") or []:
            pid = str(paper.get("id") or "").strip()
            if not pid:
                continue
            key = _canonical_id(pid)
            if key not in preferred_id or _version_number(pid) > _version_number(preferred_id[key]):
                preferred_id[key] = pid

    def resolve_id(value: Any) -> str:
        pid = str(value or "").strip()
        return preferred_id.get(_canonical_id(pid), pid)

    papers: Dict[str, Dict[str, Any]] = {}
    queries: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    global_ids: Dict[str, None] = {}
    statistics = []
    # Load metadata from all shards before resolving version aliases.
    for _, _, payload in payloads:
        for item in payload.get("papers") or []:
            pid = str(item.get("id") or "").strip()
            if not pid:
                continue
            effective_id = resolve_id(pid)
            incoming = dict(item)
            incoming["id"] = effective_id
            existing = papers.get(effective_id)
            if existing is None:
                papers[effective_id] = incoming
            else:
                existing["tags"] = sorted(set(existing.get("tags") or []) | set(incoming.get("tags") or []))
                if pid == effective_id:
                    # Use the chosen version's nonempty metadata preferentially.
                    for field, value in incoming.items():
                        if field not in ("id", "tags") and value:
                            existing[field] = value
                else:
                    for field, value in incoming.items():
                        if field not in ("id", "tags") and not existing.get(field) and value:
                            existing[field] = value

    for start, end, payload in payloads:
        for pid in payload.get("global_candidate_ids") or []:
            global_ids[resolve_id(pid)] = None

        for q in payload.get("queries") or []:
            key = _query_key(q)
            if not any(key):
                continue
            combined = queries.get(key)
            if combined is None:
                combined = {k: v for k, v in q.items() if k not in ("ranked", "sim_scores")}
                combined["ranked"] = []
                combined["sim_scores"] = {}
                queries[key] = combined

            # Keep the best per-shard Rerank result. Do not impose a new
            # global Top N after the union: that would undo time slicing.
            candidates = combined.setdefault("_ranked_by_id", {})
            for row in q.get("ranked") or []:
                pid = resolve_id(row.get("paper_id"))
                if not pid or pid not in papers:
                    continue
                new_row = dict(row, paper_id=pid)
                old = candidates.get(pid)
                if old is None or (
                    float(new_row.get("star_rating") or 0),
                    float(new_row.get("score") or 0),
                ) > (
                    float(old.get("star_rating") or 0),
                    float(old.get("score") or 0),
                ):
                    candidates[pid] = new_row

            for pid, info in (q.get("sim_scores") or {}).items():
                effective_id = resolve_id(pid)
                if effective_id not in papers:
                    continue
                old = combined["sim_scores"].get(effective_id)
                if old is None or float(info.get("score") or 0) > float(old.get("score") or 0):
                    combined["sim_scores"][effective_id] = dict(info)

        statistics.append({
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "papers": len(payload.get("papers") or []),
            "global_candidates": len(payload.get("global_candidate_ids") or []),
        })

    for combined in queries.values():
        rows = list(combined.pop("_ranked_by_id", {}).values())
        rows.sort(key=lambda x: (-float(x.get("star_rating") or 0),
                                 -float(x.get("score") or 0),
                                 str(x.get("paper_id") or "")))
        combined["ranked"] = rows
        # Rank is only used for retrieval tracing here; Step 4 reads ranked.
        sim = combined.get("sim_scores") or {}
        order = sorted(sim, key=lambda k: (-float(sim[k].get("score") or 0), k))
        combined["sim_scores"] = {
            pid: dict(sim[pid], rank=i) for i, pid in enumerate(order, start=1)
        }

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "papers": list(papers.values()),
        "queries": list(queries.values()),
        "global_candidate_ids": list(global_ids),
        "time_sharding": {
            "enabled": True,
            "shard_days": 10,
            "full_run_date": full_token,
            "shards": statistics,
            "merged_unique_papers": len(papers),
            "merged_queries": len(queries),
            "review_candidate_ids": len({
                row["paper_id"]
                for q in queries.values()
                for row in q.get("ranked") or []
                if int(row.get("star_rating") or 0) >= 4
            }),
        },
    }
    dest = Path(output_file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
