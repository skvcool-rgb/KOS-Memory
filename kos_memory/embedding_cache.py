"""
Sprint 2e: Embedding cache (I8).

Content-addressed cache for embeddings. Same text → same sha256 → same vector.
Avoids re-calling ML daemon on WAL replay or partial file edits.

Storage: SQLite key-value store (text_sha256 → float32 BLOB).
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from . import config


SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    text_sha256  TEXT PRIMARY KEY,
    vector       BLOB NOT NULL,
    created_at   TEXT NOT NULL
);
"""


class EmbeddingCache:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @staticmethod
    def _text_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> np.ndarray | None:
        key = self._text_key(text)
        cur = self._conn.execute(
            "SELECT vector FROM embeddings WHERE text_sha256 = ?", (key,)
        )
        row = cur.fetchone()
        if not row:
            return None
        vec = np.frombuffer(row[0], dtype=np.float32)
        if vec.shape[0] != config.EMBEDDING_DIM:
            # I9: dim mismatch → cache miss (will re-encode)
            return None
        return vec.copy()  # return writable copy (np.frombuffer is read-only)

    def put(self, text: str, vector: np.ndarray) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape != (config.EMBEDDING_DIM,):
            raise ValueError(
                f"embedding shape {arr.shape}, expected ({config.EMBEDDING_DIM},)"
            )
        import time
        key = self._text_key(text)
        self._conn.execute(
            """INSERT OR REPLACE INTO embeddings (text_sha256, vector, created_at)
               VALUES (?, ?, ?)""",
            (key, arr.tobytes(),
             time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        )
        self._conn.commit()

    def get_or_compute(self, text: str, compute_fn) -> np.ndarray:
        """Return cached vector or compute via compute_fn and cache it."""
        cached = self.get(text)
        if cached is not None:
            return cached
        vec = compute_fn(text)
        self.put(text, vec)
        return vec

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM embeddings")
        return cur.fetchone()[0]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
