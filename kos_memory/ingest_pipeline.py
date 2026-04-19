"""
Sprint 4: Ingest pipeline.

Takes raw text + optional file_path + session metadata, runs through:
  1. stale-chunk removal (if re-ingesting a file)
  2. contextual summary (if file_path provided, cached by content hash)
  3. chunker (smart prose/code splitter)
  4. prepend contextual header per chunk
  5. embedding (via ML daemon + cache)
  6. atomic insert into chunk_store + FAISS + BM25 rebuild
  7. graph node + edge addition
  8. WAL markers around the whole thing
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .chunker import chunk_text
from .chunk_store import ChunkStore
from .embedding_cache import EmbeddingCache
from .graph_retriever import GraphRetriever
from .index_manager import IndexManager
from .ml_client import MLClient
from .summarizer import contextualize_chunk, get_summary
from .wal import WriteAheadLog, WalTransaction


@dataclass
class IngestResult:
    chunks_added: int
    chunks_removed: int
    bytes_processed: int
    summary_cache_hit: bool
    latency_ms: float
    wal_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks_added": self.chunks_added,
            "chunks_removed": self.chunks_removed,
            "bytes_processed": self.bytes_processed,
            "summary_cache_hit": self.summary_cache_hit,
            "latency_ms": round(self.latency_ms, 2),
            "wal_id": self.wal_id,
        }


class IngestPipeline:
    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root).resolve()
        self.cache_dir = config.project_cache_dir(self.project_root)
        self.chunk_store = ChunkStore(self.cache_dir / config.FILE_CHUNKS_DB)
        self.indexes = IndexManager(self.cache_dir)
        self.graph = GraphRetriever(self.cache_dir / config.FILE_BRAIN)
        self.graph.load()
        self.emb_cache = EmbeddingCache(
            self.cache_dir / config.FILE_EMBEDDING_CACHE
        )
        self.wal = WriteAheadLog(self.cache_dir / config.FILE_INGEST_LOG)
        self.ml = MLClient()
        self.summaries_path = self.cache_dir / config.FILE_SUMMARIES

    # ── Embedding (with cache I8) ─────────────────────────
    def _embed_batch(self, texts: list[str]) -> np.ndarray | None:
        """Embed texts, using cache for known sha256 matches."""
        if not texts:
            return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)

        # Check cache for each
        needed_idx: list[int] = []
        results: list[np.ndarray | None] = [None] * len(texts)
        for i, t in enumerate(texts):
            cached = self.emb_cache.get(t)
            if cached is not None:
                results[i] = cached
            else:
                needed_idx.append(i)

        if needed_idx:
            needed_texts = [texts[i] for i in needed_idx]
            new_vecs = self.ml.encode(needed_texts)
            if new_vecs is None or len(new_vecs) != len(needed_texts):
                return None
            for idx, vec in zip(needed_idx, new_vecs):
                results[idx] = vec
                self.emb_cache.put(texts[idx], vec)

        # Stack
        stacked = np.vstack([r for r in results if r is not None])
        return stacked

    # ── Main ingest ───────────────────────────────────────
    def ingest(
        self,
        text: str,
        *,
        file_path: str | None = None,
        session_id: str | None = None,
        kind_hint: str | None = None,
    ) -> IngestResult:
        t0 = time.perf_counter()
        bytes_processed = len(text.encode("utf-8"))

        # Open WAL transaction
        payload = {
            "file_path": file_path,
            "session_id": session_id,
            "bytes": bytes_processed,
        }

        with WalTransaction(self.wal, "ingest", payload) as tx:
            # 1. Stale removal for re-ingest of same file
            removed: list[str] = []
            if file_path:
                removed = self.chunk_store.delete_chunks_by_file(file_path)
                if removed:
                    self.indexes.faiss_remove(removed)

            # 2. Summary (S1-S6 fixes — cached by content hash)
            summary = ""
            summary_hit = False
            if file_path:
                summary_before = self._summary_was_cached(file_path, text)
                try:
                    entry = get_summary(file_path, text, self.summaries_path)
                    summary = entry.summary
                    summary_hit = summary_before
                except Exception:
                    summary = text[:150]

            # 3. Chunk (C1/C2/C3)
            raw_chunks = chunk_text(text)
            if not raw_chunks:
                return IngestResult(
                    chunks_added=0, chunks_removed=len(removed),
                    bytes_processed=bytes_processed,
                    summary_cache_hit=summary_hit,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    wal_id=tx.wal_id,
                )

            # 4. Prepend contextual header per chunk
            date = time.strftime("%Y-%m-%d", time.gmtime())
            contextualized = [
                contextualize_chunk(
                    c.text,
                    file_path=file_path or "<stream>",
                    summary=summary,
                    session_id=session_id,
                    date=date,
                )
                for c in raw_chunks
            ]

            # 5. Embed (ML daemon + cache)
            vectors = self._embed_batch(contextualized)
            if vectors is None or len(vectors) != len(contextualized):
                # ML daemon unreachable → ingest text-only, no embeddings
                vectors = None

            # 6. Bulk insert
            bulk = []
            for c, ctx_text in zip(raw_chunks, contextualized):
                entry = {
                    "text": ctx_text,
                    "file_path": file_path,
                    "session_id": session_id,
                    "project_root": str(self.project_root),
                    "kind": kind_hint or c.kind,
                    "language": c.language,
                }
                bulk.append(entry)

            # Insert chunks (ChunkStore auto-generates UUIDs)
            # We need them back to wire FAISS + graph
            import uuid as _uuid
            for entry in bulk:
                entry["chunk_id"] = str(_uuid.uuid4())
            inserted = self.chunk_store.add_chunks_bulk(bulk)

            # 7. Update FAISS
            if vectors is not None:
                added_ids = [b["chunk_id"] for b in bulk]
                self.indexes.faiss_add(added_ids, vectors)
                # Also stash into ChunkStore for future rebuilds
                for cid, vec in zip(added_ids, vectors):
                    try:
                        self.chunk_store.update_embedding(cid, vec)
                    except Exception:
                        pass

            # 8. Rebuild BM25 (fast at project scale)
            all_chunks = [
                (c.chunk_id, c.text) for c in self.chunk_store.iter_all()
            ]
            self.indexes.rebuild_bm25(all_chunks)

            # 9. Graph updates
            for entry in bulk:
                self.graph.add_chunk(entry["chunk_id"], entry["text"])
            # Also keep inverted index consistent with the full corpus
            self.graph.rebuild_inverted_index(all_chunks)

            # 10. Save all indexes atomically
            self.indexes.save_all()
            self.graph.save()

            latency = (time.perf_counter() - t0) * 1000
            return IngestResult(
                chunks_added=inserted,
                chunks_removed=len(removed),
                bytes_processed=bytes_processed,
                summary_cache_hit=summary_hit,
                latency_ms=latency,
                wal_id=tx.wal_id,
            )

    def _summary_was_cached(self, file_path: str, content: str) -> bool:
        """Check without generating a new summary."""
        import hashlib
        import json
        if not self.summaries_path.exists():
            return False
        try:
            cache = json.loads(self.summaries_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        normalized = config.normalize_path(file_path)
        key_material = (normalized + "\n" + content).encode("utf-8")
        key = hashlib.sha256(key_material).hexdigest()[:16]
        return key in cache

    def close(self) -> None:
        self.chunk_store.close()
        self.emb_cache.close()
