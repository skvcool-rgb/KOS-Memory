"""
Sprint 0: Benchmark runner scaffold.

Reads benchmark/queries.json, executes each query against the kos-memory
pipeline, computes Recall@50, nDCG@5, Precision@1.

Usage:
    python benchmark/run.py --project <path> [--mode L1-only|full]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QUERIES_PATH = Path(__file__).parent / "queries.json"


@dataclass
class QueryResult:
    query_id: str
    query: str
    stratum: str
    expected_contains: list[str]
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieved_texts: list[str] = field(default_factory=list)
    recall_at_50: float = 0.0
    ndcg_at_5: float = 0.0
    precision_at_1: float = 0.0
    latency_ms: float = 0.0
    notes: str = ""


def load_queries(path: Path = QUERIES_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)["queries"]


def text_contains_all(text: str, keywords: list[str]) -> bool:
    """True if all expected keywords appear in text (case-insensitive)."""
    t = text.lower()
    return all(kw.lower() in t for kw in keywords)


def text_contains_any(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return any(kw.lower() in t for kw in keywords)


def compute_metrics(
    retrieved_texts: list[str],
    expected_contains: list[str],
    top_k_ndcg: int = 5,
) -> tuple[float, float, float]:
    """Compute (recall@50, nDCG@5, precision@1) using keyword match as relevance."""
    if not retrieved_texts:
        return 0.0, 0.0, 0.0

    # Recall@50: is at least one matching chunk in top-50?
    recall_at_50 = 1.0 if any(
        text_contains_any(t, expected_contains) for t in retrieved_texts[:50]
    ) else 0.0

    # nDCG@5: binary relevance
    # DCG = Σ rel_i / log2(i+1), i from 1
    # IDCG = log2(2) + log2(3) + ... for all relevant in top k
    rels = [
        1.0 if text_contains_any(t, expected_contains) else 0.0
        for t in retrieved_texts[:top_k_ndcg]
    ]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    n_relevant_in_topk = sum(rels)
    ideal_rels = [1.0] * int(n_relevant_in_topk) + [0.0] * (
        top_k_ndcg - int(n_relevant_in_topk)
    )
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal_rels))
    ndcg_at_5 = dcg / idcg if idcg > 0 else 0.0

    # Precision@1
    precision_at_1 = rels[0] if rels else 0.0

    return recall_at_50, ndcg_at_5, precision_at_1


def run_mock_retriever(query: str) -> list[dict[str, Any]]:
    """Placeholder before Sprint 3 query CLI exists."""
    return []


def run_real_retriever(query: str, project: str, mode: str) -> list[dict[str, Any]]:
    """Call kos-query CLI (Sprint 3+). Returns list of {chunk_id, text, score}."""
    import subprocess
    cli_path = Path(__file__).parent.parent / "cli" / "query.py"
    if not cli_path.exists():
        return run_mock_retriever(query)

    result = subprocess.run(
        [
            sys.executable, str(cli_path),
            "--project", project,
            "--query", query,
            "--mode", mode,
            "--top-k", "50",
            "--format", "json",
        ],
        capture_output=True, text=True, timeout=30,
        encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        return []
    try:
        payload = json.loads(result.stdout)
        return payload.get("results", [])
    except Exception:
        return []


def run_benchmark(
    project: str,
    mode: str = "deep",
    verbose: bool = True,
) -> tuple[list[QueryResult], dict[str, Any]]:
    """Execute all queries, compute metrics, return per-query + summary."""
    queries = load_queries()
    results: list[QueryResult] = []

    for q in queries:
        import time as _time
        t0 = _time.perf_counter()
        retrieved = run_real_retriever(q["query"], project, mode)
        latency = (_time.perf_counter() - t0) * 1000

        texts = [r.get("text", "") for r in retrieved]
        ids = [r.get("chunk_id", "") for r in retrieved]

        recall, ndcg, prec = compute_metrics(texts, q["expected_contains"])

        qr = QueryResult(
            query_id=q["id"],
            query=q["query"],
            stratum=q["stratum"],
            expected_contains=q["expected_contains"],
            retrieved_chunk_ids=ids[:50],
            retrieved_texts=[t[:200] for t in texts[:5]],
            recall_at_50=recall,
            ndcg_at_5=ndcg,
            precision_at_1=prec,
            latency_ms=round(latency, 1),
            notes=q.get("notes", ""),
        )
        results.append(qr)

        if verbose:
            status = "[OK]" if recall == 1.0 else "[MISS]"
            print(
                f"  {status} [{q['stratum']}] {q['query'][:55]:<55} "
                f"R@50={recall:.2f}  nDCG@5={ndcg:.3f}  P@1={prec:.2f}  "
                f"t={latency:.0f}ms"
            )

    # Aggregates
    def avg(key: str) -> float:
        vals = [getattr(r, key) for r in results]
        return sum(vals) / len(vals) if vals else 0.0

    def per_stratum(key: str) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for r in results:
            out.setdefault(r.stratum, []).append(getattr(r, key))
        return {k: round(sum(v) / len(v), 3) for k, v in out.items()}

    summary = {
        "total_queries": len(results),
        "recall_at_50": round(avg("recall_at_50"), 3),
        "ndcg_at_5": round(avg("ndcg_at_5"), 3),
        "precision_at_1": round(avg("precision_at_1"), 3),
        "latency_p50_ms": round(sorted(r.latency_ms for r in results)[len(results) // 2], 1),
        "latency_p95_ms": round(sorted(r.latency_ms for r in results)[int(len(results) * 0.95)], 1),
        "per_stratum": {
            "recall_at_50": per_stratum("recall_at_50"),
            "ndcg_at_5": per_stratum("ndcg_at_5"),
            "precision_at_1": per_stratum("precision_at_1"),
        },
    }
    return results, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.getcwd(),
                    help="Project directory (where .kos-memory/ lives)")
    ap.add_argument("--mode", choices=["hook", "midsession", "deep"], default="deep")
    ap.add_argument("--output", default=None, help="Write JSON report to file")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    print("=" * 72)
    print(f"  kos-memory benchmark  |  project={args.project}  |  mode={args.mode}")
    print("=" * 72)

    results, summary = run_benchmark(args.project, args.mode, not args.quiet)

    print()
    print("=" * 72)
    print("  SUMMARY")
    print("=" * 72)
    print(f"  Recall@50:      {summary['recall_at_50']:.3f}")
    print(f"  nDCG@5:         {summary['ndcg_at_5']:.3f}")
    print(f"  Precision@1:    {summary['precision_at_1']:.3f}")
    print(f"  Latency p50:    {summary['latency_p50_ms']:.1f} ms")
    print(f"  Latency p95:    {summary['latency_p95_ms']:.1f} ms")
    print()
    print("  Per-stratum Recall@50:")
    for stratum, val in summary["per_stratum"]["recall_at_50"].items():
        print(f"    {stratum:<22} {val:.3f}")

    # Acceptance gate
    gates = {
        "Recall@50 >= 0.85": summary["recall_at_50"] >= 0.85,
        "nDCG@5 >= 0.70": summary["ndcg_at_5"] >= 0.70,
        "P@1 >= 0.55": summary["precision_at_1"] >= 0.55,
    }
    print()
    print("  ACCEPTANCE GATES (Day 1):")
    for check, passed in gates.items():
        print(f"    [{'PASS' if passed else 'FAIL'}] {check}")

    if args.output:
        report = {
            "summary": summary,
            "per_query": [
                {
                    "id": r.query_id, "query": r.query, "stratum": r.stratum,
                    "recall_at_50": r.recall_at_50, "ndcg_at_5": r.ndcg_at_5,
                    "precision_at_1": r.precision_at_1, "latency_ms": r.latency_ms,
                    "retrieved_sample": r.retrieved_texts[:3],
                }
                for r in results
            ],
        }
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n  Report written: {args.output}")

    # Exit code: 0 if all gates pass, 1 otherwise
    sys.exit(0 if all(gates.values()) else 1)


if __name__ == "__main__":
    main()
