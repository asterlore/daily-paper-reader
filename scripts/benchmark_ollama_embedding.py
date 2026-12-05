#!/usr/bin/env python3
"""Benchmark Ollama BGE-M3 with actual DPR raw arXiv paper metadata.

Requires numpy + requests (both part of DPR); no Torch/HF download.
Input: archive/<run>/raw/arxiv_papers_<run>.json, or any list of records
with title and abstract. No synthetic repeated text is used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_loader import OllamaSentenceTransformer, RemoteSentenceTransformer


def load_documents(path: Path, limit: int) -> list[str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("papers") or []
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON list or {'papers': [...]} payload")
    texts = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "").strip()
        abstract = str(row.get("abstract") or "").strip()
        if not title and not abstract:
            continue
        texts.append(f"Title: {title}\nAbstract: {abstract}")
        if 0 < limit <= len(texts):
            break
    if not texts:
        raise ValueError("No usable titles/abstracts found in input")
    return texts


def embed(model, texts: list[str], batch: int) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    matrix = model.encode(
        texts, batch_size=batch, convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(matrix, dtype=np.float32), time.perf_counter() - start


def compare_topk(a: np.ndarray, b: np.ndarray, k: int, queries: list[str],
                 old_model: RemoteSentenceTransformer,
                 new_model: OllamaSentenceTransformer, batch: int) -> list[dict]:
    # Scores cannot be compared across dimensions; use overlap of IDs only.
    result = []
    a_queries, _ = embed(old_model, ["query: " + q for q in queries], batch)
    b_queries, _ = embed(new_model, queries, batch)
    for index, query in enumerate(queries):
        n = min(k, len(a))
        old = set(np.argsort(-(a @ a_queries[index]))[:n].tolist())
        new = set(np.argsort(-(b @ b_queries[index]))[:n].tolist())
        result.append({
            "query": query, "top_k": n,
            "overlap": len(old & new), "overlap_fraction": round(len(old & new) / n, 4)
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="DPR raw arXiv JSON with real title and abstract")
    parser.add_argument("--limit", type=int, default=500, help="papers for trial; 0 means all")
    parser.add_argument("--batch-sizes", default="8,16,32")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--ollama-model", default="ollama/bge-m3:latest")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--compare-remote", action="store_true", help="Also compute remote BGE-small Top-K overlap (slow/paid)")
    parser.add_argument("--remote-url", default="https://zwwen.online/embed")
    parser.add_argument("--remote-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--remote-api-key", default="")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    texts = load_documents(args.input, args.limit)
    batches = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    if not batches or any(x < 1 for x in batches):
        parser.error("--batch-sizes must be positive integers")

    ollama = OllamaSentenceTransformer(
        model_name=args.ollama_model, endpoint=args.ollama_url,
        timeout=args.timeout, log=lambda _: None,
    )
    # Warm up before timing, matching the user's previous Ollama test.
    embed(ollama, texts[:min(2, len(texts))], batches[0])
    data = {"input": str(args.input), "paper_count": len(texts),
            "ollama_model": ollama.model_name, "runs": []}
    best_matrix = None
    for batch in batches:
        matrix, seconds = embed(ollama, texts, batch)
        data["runs"].append({
            "batch_size": batch, "seconds": round(seconds, 3),
            "papers_per_second": round(len(texts) / seconds, 2),
            "dimensions": matrix.shape[1],
        })
        print(f"batch={batch:>3}  papers={len(texts):>5}  "
              f"speed={len(texts)/seconds:>8.2f}/s  elapsed={seconds:.2f}s  dim={matrix.shape[1]}")
        if best_matrix is None or seconds < best_matrix[1]:
            best_matrix = (matrix, seconds)

    if args.compare_remote:
        remote = RemoteSentenceTransformer(
            model_name=args.remote_model, endpoint=args.remote_url,
            api_key=args.remote_api_key, log=lambda _: None,
        )
        old_vec, seconds = embed(remote, texts, 8)
        data["remote"] = {
            "model": args.remote_model,
            "seconds": round(seconds, 3),
            "papers_per_second": round(len(texts) / seconds, 2),
            "dimensions": old_vec.shape[1],
        }
        queries = [
            "single-cell genetic perturbation prediction",
            "gene expression encoder representation learning",
            "state transition decoder attention rank collapse",
            "drug perturbation out of distribution generalization",
        ]
        data["topk_overlap"] = compare_topk(
            old_vec, best_matrix[0], args.top_k, queries, remote, ollama, 16,
        )
        print("Top-K overlaps (index identity; no mixed-vector cosine):")
        for row in data["topk_overlap"]:
            print(f"  {row['overlap']:>3}/{row['top_k']} {row['query']}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
