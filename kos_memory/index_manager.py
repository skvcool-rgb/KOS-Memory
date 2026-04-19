"""
Sprint 2f: BM25 + FAISS index manager.

Applies:
  - I2 (MUST-FIX): FAISS atomic write via .tmp + os.replace
  - I3 (MUST-FIX): FAISS IndexIDMap wrapper (prevents ID shift on remove)
  - I6 (MUST-FIX scale): rebuild BM25 quickly (inline implementation)
  - I9 (nice):    dimension sanity check

Design:
  - BM25 rebuilt from scratch on every change (fast for <100k chunks)
  - FAISS incremental: add_with_ids() / remove_ids()
  - Both persist to disk atomically
"""
from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    faiss = None

from . import config
from .bm25_inline import BM25Okapi, tokenize


def chunk_int_id(chunk_uuid: str) -> int:
    """
    Deterministic positive int64 ID from UUID string.
    I3: used for FAISS IndexIDMap.add_with_ids.
    """
    h = hashlib.sha256(chunk_uuid.encode("utf-8")).hexdigest()
    return int(h[:16], 16) & ((1 << 63) - 1)


class BM25Index:
    """Persistable BM25 index backed by inline Okapi implementation."""

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []

    def rebuild(self, chunks: list[tuple[str, str]]) -> None:
        """chunks = [(chunk_id, text), ...]"""
        self._chunk_ids = [cid for cid, _ in chunks]
        tokenized = [tokenize(text) for _, text in chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        if self._bm25 is None or not self._chunk_ids:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        top = self._bm25.get_top_n(q_tokens, top_k)
        return [(self._chunk_ids[i], s) for i, s in top]

    def save(self, path: Path) -> None:
        """I2-style atomic write."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            pickle.dump({
                "bm25": self._bm25,
                "chunk_ids": self._chunk_ids,
            }, f)
        os.replace(tmp, path)

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("rb") as f:
            data = pickle.load(f)
        self._bm25 = data.get("bm25")
        self._chunk_ids = data.get("chunk_ids", [])


class FaissIndex:
    """FAISS inner-product index with IndexIDMap (I3)."""

    def __init__(self, dim: int = config.EMBEDDING_DIM):
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss-cpu not installed")
        self.dim = dim
        base = faiss.IndexFlatIP(dim)
        self._index = faiss.IndexIDMap(base)
        # Map chunk_int_id → chunk_uuid for result translation
        self._id_to_uuid: dict[int, str] = {}

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        if len(chunk_ids) == 0:
            return
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.shape[-1] != self.dim:
            raise ValueError(
                f"vector dim {arr.shape[-1]} != expected {self.dim}"  # I9
            )
        int_ids = np.array(
            [chunk_int_id(cid) for cid in chunk_ids], dtype=np.int64
        )
        # Avoid double-add: remove existing IDs first
        try:
            self._index.remove_ids(int_ids)
        except Exception:
            pass
        self._index.add_with_ids(arr, int_ids)
        for cid, iid in zip(chunk_ids, int_ids.tolist()):
            self._id_to_uuid[iid] = cid

    def remove(self, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0
        int_ids = np.array(
            [chunk_int_id(cid) for cid in chunk_ids], dtype=np.int64
        )
        removed = self._index.remove_ids(int_ids)
        for iid in int_ids.tolist():
            self._id_to_uuid.pop(iid, None)
        return int(removed)

    def search(
        self, query_vec: np.ndarray, top_k: int = 50
    ) -> list[tuple[str, float]]:
        if self._index.ntotal == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        if q.shape[-1] != self.dim:
            raise ValueError(f"query dim {q.shape[-1]} != {self.dim}")
        scores, ids = self._index.search(q, min(top_k, self._index.ntotal))
        out: list[tuple[str, float]] = []
        for score, iid in zip(scores[0].tolist(), ids[0].tolist()):
            if iid == -1:
                continue
            cid = self._id_to_uuid.get(iid)
            if cid:
                out.append((cid, float(score)))
        return out

    def count(self) -> int:
        return int(self._index.ntotal)

    def save(self, path: Path) -> None:
        """I2: atomic write via .tmp + os.replace."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".tmp"
        faiss.write_index(self._index, tmp)
        # Also save the uuid map sidecar
        uuid_path = path.with_suffix(path.suffix + ".uuids")
        uuid_tmp = str(uuid_path) + ".tmp"
        with open(uuid_tmp, "wb") as f:
            pickle.dump(self._id_to_uuid, f)
        os.replace(tmp, path)
        os.replace(uuid_tmp, uuid_path)

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        self._index = faiss.read_index(str(path))
        uuid_path = path.with_suffix(path.suffix + ".uuids")
        if uuid_path.exists():
            with uuid_path.open("rb") as f:
                self._id_to_uuid = pickle.load(f)


class IndexManager:
    """Unified BM25 + FAISS index manager keyed on chunk_ids."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_path = self.cache_dir / config.FILE_BM25
        self.faiss_path = self.cache_dir / config.FILE_FAISS
        self.bm25 = BM25Index()
        self.faiss: FaissIndex | None = None
        if FAISS_AVAILABLE:
            self.faiss = FaissIndex()
        self._load_all()

    def _load_all(self) -> None:
        self.bm25.load(self.bm25_path)
        if self.faiss is not None:
            self.faiss.load(self.faiss_path)

    def save_all(self) -> None:
        self.bm25.save(self.bm25_path)
        if self.faiss is not None:
            self.faiss.save(self.faiss_path)

    def rebuild_bm25(self, chunks: list[tuple[str, str]]) -> None:
        """BM25 is rebuilt from whole corpus on any change (fast, <1s at 100k)."""
        self.bm25.rebuild(chunks)

    def faiss_add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        if self.faiss is not None:
            self.faiss.add(chunk_ids, vectors)

    def faiss_remove(self, chunk_ids: list[str]) -> int:
        if self.faiss is not None:
            return self.faiss.remove(chunk_ids)
        return 0

    def search_bm25(self, query: str, top_k: int = 50):
        return self.bm25.search(query, top_k)

    def search_dense(self, query_vec: np.ndarray, top_k: int = 50):
        if self.faiss is None:
            return []
        return self.faiss.search(query_vec, top_k)

    def stats(self) -> dict:
        return {
            "bm25_docs": len(self.bm25._chunk_ids),
            "faiss_docs": self.faiss.count() if self.faiss else 0,
            "faiss_available": FAISS_AVAILABLE,
        }
