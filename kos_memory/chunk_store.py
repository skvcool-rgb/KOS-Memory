"""
Sprint 2c: ChunkStore — SQLite-backed chunk + embedding storage.

Applies:
  - I5 (MUST-FIX): PRAGMA user_version schema gate, migration-ready
  - Idempotent INSERT OR IGNORE (I4 support)
  - Atomic transactions (BEGIN/COMMIT/ROLLBACK)
  - BLOB storage for embeddings (float32 → bytes → float32)
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from . import config

CURRENT_SCHEMA = config.CURRENT_SCHEMA_VERSION


SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,    -- UUID v4
    text            TEXT NOT NULL,
    file_path       TEXT,
    file_path_norm  TEXT,                -- normalized (for dedup + deletion)
    session_id      TEXT,
    project_root    TEXT,
    kind            TEXT NOT NULL,       -- 'prose' | 'code'
    language        TEXT,                -- e.g. 'python' (code chunks only)
    created_at      TEXT NOT NULL,       -- ISO timestamp
    metadata_json   TEXT,                -- arbitrary JSON extras
    embedding       BLOB                 -- float32 vector (EMBEDDING_DIM dims)
);

CREATE INDEX IF NOT EXISTS idx_chunks_file_path_norm ON chunks(file_path_norm);
CREATE INDEX IF NOT EXISTS idx_chunks_session_id    ON chunks(session_id);
CREATE INDEX IF NOT EXISTS idx_chunks_created_at    ON chunks(created_at);

CREATE TABLE IF NOT EXISTS ingest_sessions (
    session_id      TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    ended_at        TEXT,
    chunk_count     INTEGER DEFAULT 0,
    metadata_json   TEXT
);
"""


@dataclass
class ChunkRow:
    chunk_id: str
    text: str
    file_path: str | None
    file_path_norm: str | None
    session_id: str | None
    project_root: str | None
    kind: str
    language: str | None
    created_at: str
    metadata_json: str | None
    embedding: np.ndarray | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "ChunkRow":
        emb_bytes = row["embedding"]
        emb = None
        if emb_bytes:
            emb = np.frombuffer(emb_bytes, dtype=np.float32)
            if emb.shape[0] != config.EMBEDDING_DIM:
                # I9: defensive dim check
                emb = None
        return cls(
            chunk_id=row["chunk_id"], text=row["text"],
            file_path=row["file_path"], file_path_norm=row["file_path_norm"],
            session_id=row["session_id"], project_root=row["project_root"],
            kind=row["kind"], language=row["language"],
            created_at=row["created_at"], metadata_json=row["metadata_json"],
            embedding=emb,
        )


class ChunkStore:
    """
    Thread-unsafe SQLite-backed chunk store.
    Each process should instantiate its own ChunkStore.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._open_and_migrate()

    def _open_and_migrate(self) -> None:
        self._conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")

        # I5: schema version gate
        cur = self._conn.execute("PRAGMA user_version")
        version = cur.fetchone()[0]

        if version == 0:
            # Fresh DB → apply schema v1
            self._conn.executescript(SCHEMA_V1)
            self._conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA}")
            self._conn.commit()
        elif version == CURRENT_SCHEMA:
            pass  # Good
        elif version > CURRENT_SCHEMA:
            self._conn.close()
            self._conn = None
            raise RuntimeError(
                f"chunks.db schema version {version} is newer than code "
                f"({CURRENT_SCHEMA}). Upgrade kos-memory binary."
            )
        elif version < CURRENT_SCHEMA:
            self._conn.close()
            self._conn = None
            raise RuntimeError(
                f"chunks.db schema version {version} needs migration to "
                f"{CURRENT_SCHEMA}. Run kos-memory migrate."
            )

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._open_and_migrate()
        return self._conn  # type: ignore[return-value]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ── Writes ────────────────────────────────────────────
    def add_chunk(
        self,
        text: str,
        *,
        chunk_id: str | None = None,
        file_path: str | None = None,
        session_id: str | None = None,
        project_root: str | None = None,
        kind: str = "prose",
        language: str | None = None,
        created_at: str | None = None,
        metadata: dict | None = None,
        embedding: np.ndarray | None = None,
    ) -> str:
        """Insert a chunk. Returns the chunk_id (generated if not provided).
        I4: INSERT OR IGNORE on chunk_id for idempotency.
        """
        import time
        chunk_id = chunk_id or str(uuid.uuid4())
        file_path_norm = config.normalize_path(file_path) if file_path else None
        created_at = created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta_json = json.dumps(metadata) if metadata else None

        emb_blob: bytes | None = None
        if embedding is not None:
            arr = np.asarray(embedding, dtype=np.float32)
            if arr.shape != (config.EMBEDDING_DIM,):
                raise ValueError(
                    f"embedding shape {arr.shape}, expected ({config.EMBEDDING_DIM},)"
                )
            emb_blob = arr.tobytes()

        self.conn.execute(
            """INSERT OR IGNORE INTO chunks
               (chunk_id, text, file_path, file_path_norm, session_id,
                project_root, kind, language, created_at, metadata_json, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (chunk_id, text, file_path, file_path_norm, session_id,
             project_root, kind, language, created_at, meta_json, emb_blob),
        )
        self.conn.commit()
        return chunk_id

    def add_chunks_bulk(self, chunks: list[dict]) -> int:
        """Atomic multi-insert. Returns count of newly inserted rows."""
        import time
        inserted = 0
        try:
            self.conn.execute("BEGIN")
            for c in chunks:
                cid = c.get("chunk_id") or str(uuid.uuid4())
                fp = c.get("file_path")
                fp_norm = config.normalize_path(fp) if fp else None
                created = c.get("created_at") or time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                )
                meta = c.get("metadata")
                meta_json = json.dumps(meta) if meta else None
                emb = c.get("embedding")
                emb_blob: bytes | None = None
                if emb is not None:
                    arr = np.asarray(emb, dtype=np.float32)
                    if arr.shape == (config.EMBEDDING_DIM,):
                        emb_blob = arr.tobytes()
                cur = self.conn.execute(
                    """INSERT OR IGNORE INTO chunks
                       (chunk_id, text, file_path, file_path_norm, session_id,
                        project_root, kind, language, created_at,
                        metadata_json, embedding)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (cid, c["text"], fp, fp_norm, c.get("session_id"),
                     c.get("project_root"), c.get("kind", "prose"),
                     c.get("language"), created, meta_json, emb_blob),
                )
                if cur.rowcount > 0:
                    inserted += 1
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return inserted

    def update_embedding(self, chunk_id: str, embedding: np.ndarray) -> None:
        arr = np.asarray(embedding, dtype=np.float32)
        assert arr.shape == (config.EMBEDDING_DIM,), (
            f"dim mismatch: {arr.shape} vs {config.EMBEDDING_DIM}"
        )
        self.conn.execute(
            "UPDATE chunks SET embedding = ? WHERE chunk_id = ?",
            (arr.tobytes(), chunk_id),
        )
        self.conn.commit()

    def delete_chunks_by_file(self, file_path: str) -> list[str]:
        """Remove all chunks belonging to a file. Returns deleted chunk_ids
        so caller can sync downstream indexes.
        """
        fp_norm = config.normalize_path(file_path)
        cur = self.conn.execute(
            "SELECT chunk_id FROM chunks WHERE file_path_norm = ?",
            (fp_norm,),
        )
        ids = [r["chunk_id"] for r in cur.fetchall()]
        if ids:
            self.conn.execute(
                "DELETE FROM chunks WHERE file_path_norm = ?", (fp_norm,)
            )
            self.conn.commit()
        return ids

    # ── Reads ─────────────────────────────────────────────
    def get_chunk(self, chunk_id: str) -> ChunkRow | None:
        cur = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        )
        row = cur.fetchone()
        return ChunkRow.from_row(row) if row else None

    def get_chunks(self, chunk_ids: list[str]) -> list[ChunkRow]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        cur = self.conn.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        return [ChunkRow.from_row(r) for r in cur.fetchall()]

    def iter_all(self) -> Iterator[ChunkRow]:
        cur = self.conn.execute("SELECT * FROM chunks ORDER BY created_at ASC")
        for row in cur:
            yield ChunkRow.from_row(row)

    def count(self) -> int:
        cur = self.conn.execute("SELECT COUNT(*) FROM chunks")
        return cur.fetchone()[0]

    def count_with_embeddings(self) -> int:
        cur = self.conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
        )
        return cur.fetchone()[0]
