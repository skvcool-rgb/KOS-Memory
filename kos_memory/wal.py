"""
Sprint 2d: Write-ahead log (WAL).

Provides cross-system atomicity across SQLite + FAISS + BM25. On crash,
pending entries are replayed idempotently.

Fixes:
  - I1 (MUST-FIX): atomicity across 3 files via WAL
  - I4 (MUST-FIX): idempotent replay via chunk_id UUID + INSERT OR IGNORE

Format (JSONL):
    {"wal_id": "...", "op": "ingest", "status": "pending", "payload": {...},
     "ts": "2026-..."}
    {"wal_id": "...", "status": "committed", "ts": "2026-..."}

On startup: scan entries with status=pending AND no matching committed marker.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class WalEntry:
    wal_id: str
    op: str
    status: str            # "pending" or "committed"
    payload: dict[str, Any] = field(default_factory=dict)
    ts: str = ""

    def to_line(self) -> str:
        return json.dumps({
            "wal_id": self.wal_id,
            "op": self.op,
            "status": self.status,
            "payload": self.payload,
            "ts": self.ts,
        }, ensure_ascii=False)


class WriteAheadLog:
    """
    Append-only JSONL log. Single process per project (no cross-process locking
    required because CLI-per-invocation model; each run reads entire log).
    """

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Write path ────────────────────────────────────────
    def begin(self, op: str, payload: dict[str, Any]) -> str:
        """Append a pending entry. Returns wal_id for commit()."""
        wal_id = str(uuid.uuid4())
        entry = WalEntry(
            wal_id=wal_id,
            op=op,
            status="pending",
            payload=payload,
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self._append(entry)
        return wal_id

    def commit(self, wal_id: str) -> None:
        """Append a committed marker for the given wal_id."""
        entry = WalEntry(
            wal_id=wal_id,
            op="commit",
            status="committed",
            payload={},
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self._append(entry)

    def _append(self, entry: WalEntry) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(entry.to_line() + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())  # durability
            except Exception:
                pass  # best effort on platforms without fsync

    # ── Read path ─────────────────────────────────────────
    def iter_entries(self):
        if not self.log_path.exists():
            return
        with self.log_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                yield WalEntry(
                    wal_id=d.get("wal_id", ""),
                    op=d.get("op", ""),
                    status=d.get("status", ""),
                    payload=d.get("payload", {}),
                    ts=d.get("ts", ""),
                )

    def get_pending(self) -> list[WalEntry]:
        """Return entries with status=pending that never got a commit marker."""
        pending: dict[str, WalEntry] = {}
        committed: set[str] = set()
        for e in self.iter_entries():
            if e.status == "pending":
                pending[e.wal_id] = e
            elif e.status == "committed":
                committed.add(e.wal_id)
        return [e for wid, e in pending.items() if wid not in committed]

    def count_pending(self) -> int:
        return len(self.get_pending())

    # ── Compaction ────────────────────────────────────────
    def compact(self, keep_last_n: int = 1000) -> int:
        """
        Rewrite the log with only recent entries (to prevent unbounded growth).
        Safe to call at process shutdown.

        Returns number of entries dropped.
        """
        if not self.log_path.exists():
            return 0
        entries = list(self.iter_entries())
        if len(entries) <= keep_last_n:
            return 0

        keep = entries[-keep_last_n:]
        dropped = len(entries) - len(keep)

        # Atomic rewrite (write to tmp, then os.replace)
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix="wal_", suffix=".tmp", dir=self.log_path.parent
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                for e in keep:
                    f.write(e.to_line() + "\n")
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass
            os.replace(tmp_path, self.log_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            raise
        return dropped


class WalTransaction:
    """Context manager for atomic-ish multi-step operations.

    Usage:
        with WalTransaction(wal, "ingest", payload) as tx:
            chunk_store.add(...)
            index.add(...)
            # if any exception: no commit marker is written → entry stays pending
            # on startup, replay handler is called with the pending entry
        # on success: commit marker written
    """

    def __init__(self, wal: WriteAheadLog, op: str, payload: dict[str, Any]):
        self.wal = wal
        self.op = op
        self.payload = payload
        self.wal_id: str | None = None

    def __enter__(self) -> "WalTransaction":
        self.wal_id = self.wal.begin(self.op, self.payload)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None and self.wal_id is not None:
            self.wal.commit(self.wal_id)
        return False  # don't suppress
