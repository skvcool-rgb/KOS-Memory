"""Tests for Sprint 2d — WAL."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kos_memory.wal import WriteAheadLog, WalTransaction


def test_empty_wal_no_pending():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        assert wal.count_pending() == 0


def test_begin_creates_pending_entry():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        wid = wal.begin("ingest", {"text": "hello"})
        assert len(wid) == 36  # uuid4
        pending = wal.get_pending()
        assert len(pending) == 1
        assert pending[0].op == "ingest"
        assert pending[0].payload["text"] == "hello"


def test_commit_clears_pending():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        wid = wal.begin("ingest", {"x": 1})
        wal.commit(wid)
        assert wal.count_pending() == 0


def test_crash_leaves_entry_pending():
    """I1: begin() without commit() → entry replayed on next boot."""
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "log.jsonl"
        wal1 = WriteAheadLog(log)
        wal1.begin("ingest", {"crash": True})
        # Simulate crash: reopen WAL without commit
        wal2 = WriteAheadLog(log)
        assert wal2.count_pending() == 1
        assert wal2.get_pending()[0].payload == {"crash": True}


def test_wal_transaction_context_manager_commits_on_success():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        with WalTransaction(wal, "ingest", {"x": 1}) as tx:
            assert tx.wal_id is not None
        assert wal.count_pending() == 0


def test_wal_transaction_no_commit_on_exception():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        try:
            with WalTransaction(wal, "ingest", {"x": 1}):
                raise ValueError("boom")
        except ValueError:
            pass
        assert wal.count_pending() == 1


def test_multiple_pending_entries():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        for i in range(5):
            wal.begin("ingest", {"i": i})
        assert wal.count_pending() == 5


def test_partial_commit():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        w1 = wal.begin("op1", {"a": 1})
        w2 = wal.begin("op2", {"a": 2})
        w3 = wal.begin("op3", {"a": 3})
        wal.commit(w2)  # only middle one committed
        pending = wal.get_pending()
        assert len(pending) == 2
        assert {p.payload["a"] for p in pending} == {1, 3}


def test_compact_keeps_last_n():
    with tempfile.TemporaryDirectory() as td:
        wal = WriteAheadLog(Path(td) / "log.jsonl")
        for i in range(50):
            w = wal.begin("op", {"i": i})
            wal.commit(w)
        # Before compact: 100 lines (50 begin + 50 commit)
        dropped = wal.compact(keep_last_n=10)
        assert dropped == 90
        remaining = list(wal.iter_entries())
        assert len(remaining) == 10


def test_corrupt_line_skipped():
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "log.jsonl"
        wal = WriteAheadLog(log)
        wal.begin("op1", {"ok": True})
        # Inject a bad line
        with log.open("a", encoding="utf-8") as f:
            f.write("{ not valid json\n")
        wal.begin("op2", {"ok": True})
        pending = wal.get_pending()
        assert len(pending) == 2


def test_commit_persists_across_reopen():
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "log.jsonl"
        wal1 = WriteAheadLog(log)
        w = wal1.begin("op", {})
        wal1.commit(w)
        wal2 = WriteAheadLog(log)
        assert wal2.count_pending() == 0


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {t.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n  Total: {passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
