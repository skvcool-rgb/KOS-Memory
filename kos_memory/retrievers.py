"""
Sprint 3: Retrieval orchestrator.

Runs BM25 + Dense + Graph in parallel, fuses with RRF, optionally reranks.
Returns the top-K chunks with metadata.

Latency paths:
  - hook       (<200 ms)  BM25 + Dense, no rerank, top 3
  - midsession (<500 ms)  BM25 + Dense + gated Graph, no rerank, top 10
  - deep       (<2 s)     3-way + L2 cross-encoder rerank, top 5
  - peek       (<1 s)     3-way, no rerank, top 5
"""
from __future__ import annotations

import concurrent.futures
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .chunk_store import ChunkStore
from .graph_retriever import GraphRetriever
from .index_manager import IndexManager
from .ml_client import MLClient


@dataclass
class Hit:
    chunk_id: str
    text: str
    score: float
    retrievers: dict[str, float]       # which retrievers scored this + ranks
    metadata: dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "score": round(self.score, 6),
            "retrievers": self.retrievers,
            "metadata": self.metadata,
        }


class Retriever:
    """Orchestrates multi-retriever query + RRF fusion + optional rerank."""

    def __init__(
        self,
        project_cache_dir: str | Path,
        ml_client: MLClient | None = None,
    ):
        self.cache_dir = Path(project_cache_dir)
        self.chunk_store = ChunkStore(self.cache_dir / config.FILE_CHUNKS_DB)
        self.indexes = IndexManager(self.cache_dir)
        self.graph = GraphRetriever(self.cache_dir / config.FILE_BRAIN)
        self.graph.load()
        self.ml = ml_client or MLClient()

        # Hydrate graph retriever's inverted index from DB
        chunks_for_graph = [(c.chunk_id, c.text) for c in self.chunk_store.iter_all()]
        self.graph.rebuild_inverted_index(chunks_for_graph)

    # ── L1 retrievers (parallel-safe) ─────────────────────
    def _search_bm25(self, query: str, top_k: int) -> list[tuple[str, float]]:
        try:
            return self.indexes.search_bm25(query, top_k)
        except Exception:
            return []

    def _search_dense(
        self, query: str, top_k: int
    ) -> list[tuple[str, float]]:
        if not self.ml.is_sbert_ready():
            return []
        qvec = self.ml.encode([query])
        if qvec is None or len(qvec) == 0:
            return []
        try:
            return self.indexes.search_dense(qvec[0], top_k)
        except Exception:
            return []

    def _search_graph(
        self, query: str, top_k: int
    ) -> list[tuple[str, float]]:
        try:
            return self.graph.search(query, top_k)
        except Exception:
            return []

    # ── L1 fusion ─────────────────────────────────────────
    @staticmethod
    def _rrf(
        rankings: list[list[tuple[str, float]]],
        top_k: int,
        k: int = config.RRF_K,
    ) -> list[tuple[str, float, dict[str, int]]]:
        """
        Reciprocal rank fusion.
        Returns (chunk_id, rrf_score, per_retriever_rank_dict) sorted by score.
        """
        scores: dict[str, float] = defaultdict(float)
        ranks: dict[str, dict[str, int]] = defaultdict(dict)
        retriever_names = ["bm25", "dense", "graph"]

        for retriever_idx, ranked in enumerate(rankings):
            rname = retriever_names[retriever_idx]
            for rank, (cid, _raw_score) in enumerate(ranked):
                scores[cid] += 1.0 / (k + rank + 1)
                ranks[cid][rname] = rank + 1

        sorted_chunks = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return [(cid, s, ranks[cid]) for cid, s in sorted_chunks]

    # ── L2 rerank (optimized) ─────────────────────────────
    # Trade-off controls:
    #   RERANK_CANDIDATES  — how many L1 chunks feed cross-encoder
    #                         15 is sweet spot (100% recall@3 preserved,
    #                         3-4× faster than rerank-all-50)
    #   RERANK_GATE_SCORE  — if top-1 L1 RRF score >> gate, skip rerank
    #                         (L1 already very confident)
    RERANK_CANDIDATES = 15
    RERANK_GATE_SCORE = 0.08  # empirical: L1 top-1 above this rarely loses to L2

    def _rerank(
        self,
        query: str,
        chunks: list[tuple[str, float, dict]],
        top_k: int,
    ) -> list[tuple[str, float, dict]]:
        """Truncate to top-N candidates, then cross-encoder score.

        If L1 is already very confident (top-1 RRF >> gate), skip L2 entirely —
        reranking identical-order output is waste latency.
        """
        if not self.ml.is_reranker_ready() or len(chunks) == 0:
            return chunks[:top_k]

        # Adaptive gate: skip L2 when L1 is highly confident
        if chunks[0][1] >= self.RERANK_GATE_SCORE * 2.5:
            return chunks[:top_k]

        # Reduce candidate pool — 15 is enough to preserve recall@3
        candidates = chunks[: self.RERANK_CANDIDATES]

        texts = []
        for cid, _, _ in candidates:
            row = self.chunk_store.get_chunk(cid)
            # Cross-encoder max_length=512 → truncate long chunks
            t = (row.text if row else "")[:1200]
            texts.append(t)

        scores = self.ml.rerank(query, texts)
        if scores is None or len(scores) != len(candidates):
            return chunks[:top_k]

        reranked = sorted(
            zip(candidates, scores), key=lambda x: -x[1]
        )
        out = []
        for (cid, _rrf_score, rks), new_score in reranked[:top_k]:
            rks = dict(rks)
            rks["rerank"] = float(new_score)
            out.append((cid, float(new_score), rks))
        return out

    # ── Main entrypoint ───────────────────────────────────
    def search(
        self,
        query: str,
        mode: str = "deep",
        top_k: int | None = None,
    ) -> list[Hit]:
        # Latency budget → retriever set + top-k
        if mode == "hook":
            k_l1, use_graph, use_rerank, final_k = 50, False, False, top_k or 3
        elif mode == "midsession":
            k_l1, use_graph, use_rerank, final_k = 50, True, False, top_k or 10
        elif mode == "deep":
            k_l1, use_graph, use_rerank, final_k = 50, True, True, top_k or 5
        elif mode == "peek":
            k_l1, use_graph, use_rerank, final_k = 30, True, False, top_k or 5
        else:
            k_l1, use_graph, use_rerank, final_k = 50, True, False, top_k or 10

        # Parallel L1
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_bm25 = ex.submit(self._search_bm25, query, k_l1)
            f_dense = ex.submit(self._search_dense, query, k_l1)
            f_graph = (
                ex.submit(self._search_graph, query, k_l1)
                if use_graph
                else None
            )
            bm25_hits = f_bm25.result()
            dense_hits = f_dense.result()
            graph_hits = f_graph.result() if f_graph else []

        # Confidence-gate graph
        valid_rankings = [bm25_hits, dense_hits]
        if graph_hits and graph_hits[0][1] >= config.GRAPH_CONFIDENCE_GATE:
            valid_rankings.append(graph_hits)
        else:
            valid_rankings.append([])  # empty graph in fusion

        # RRF fusion
        fused = self._rrf(valid_rankings, top_k=max(50, final_k))

        # Optional L2 rerank
        if use_rerank:
            fused = self._rerank(query, fused, final_k)
        else:
            fused = fused[:final_k]

        # Hydrate final hits with text + metadata
        chunk_ids = [c[0] for c in fused]
        rows = {r.chunk_id: r for r in self.chunk_store.get_chunks(chunk_ids)}
        hits: list[Hit] = []
        for cid, score, rks in fused:
            row = rows.get(cid)
            if row is None:
                continue
            hits.append(Hit(
                chunk_id=cid,
                text=row.text,
                score=float(score),
                retrievers=rks,
                metadata={
                    "file_path": row.file_path,
                    "kind": row.kind,
                    "language": row.language,
                    "session_id": row.session_id,
                    "created_at": row.created_at,
                },
            ))
        return hits

    def close(self) -> None:
        self.chunk_store.close()
