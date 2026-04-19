"""Tests for Sprint 2c — ChunkStore."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from kos_memory.chunk_store import ChunkStore
from kos_memory import config


def test_create_and_open():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "chunks.db"
        store = ChunkStore(db)
        assert store.count() == 0
        store.close()


def test_schema_version_set():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "chunks.db"
        store = ChunkStore(db)
        cur = store.conn.execute("PRAGMA user_version")
        assert cur.fetchone()[0] == config.CURRENT_SCHEMA_VERSION
        store.close()


def test_reopen_preserves_state():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "chunks.db"
        s1 = ChunkStore(db)
        cid = s1.add_chunk("hello world", file_path="x.py")
        s1.close()

        s2 = ChunkStore(db)
        row = s2.get_chunk(cid)
        assert row is not None
        assert row.text == "hello world"
        s2.close()


def test_reject_newer_schema():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "chunks.db"
        s1 = ChunkStore(db)
        s1.conn.execute("PRAGMA user_version = 999")
        s1.conn.commit()
        s1.close()
        try:
            ChunkStore(db)
            assert False, "should reject newer schema"
        except RuntimeError as e:
            assert "newer" in str(e)


def test_add_chunk_returns_uuid():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        cid = store.add_chunk("text", kind="prose")
        assert len(cid) == 36  # uuid4 string
        store.close()


def test_add_chunk_with_embedding():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        vec = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        cid = store.add_chunk("text", embedding=vec)
        row = store.get_chunk(cid)
        assert row is not None
        assert row.embedding is not None
        np.testing.assert_array_almost_equal(row.embedding, vec, decimal=6)
        store.close()


def test_embedding_dim_mismatch_rejects():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        bad = np.random.rand(100).astype(np.float32)  # wrong dim
        try:
            store.add_chunk("t", embedding=bad)
            assert False, "should reject wrong dim"
        except ValueError:
            pass
        store.close()


def test_insert_or_ignore_on_duplicate_id():
    """I4 idempotency: re-insert same chunk_id is a no-op."""
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        cid = "fixed-uuid-1234"
        store.add_chunk("original", chunk_id=cid)
        store.add_chunk("DIFFERENT", chunk_id=cid)  # should be ignored
        row = store.get_chunk(cid)
        assert row.text == "original"
        store.close()


def test_delete_chunks_by_file_returns_ids():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        c1 = store.add_chunk("a", file_path="C:/test/f.py")
        c2 = store.add_chunk("b", file_path="C:/test/f.py")
        c3 = store.add_chunk("c", file_path="C:/test/other.py")
        deleted = store.delete_chunks_by_file("C:/test/f.py")
        assert set(deleted) == {c1, c2}
        assert store.get_chunk(c3) is not None
        assert store.count() == 1
        store.close()


def test_delete_honors_path_normalization():
    """S6: deletion should work regardless of path casing."""
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        store.add_chunk("a", file_path="C:/Test/F.py")
        store.add_chunk("b", file_path="c:\\test\\f.py")  # same file
        deleted = store.delete_chunks_by_file("C:/TEST/f.PY")
        assert len(deleted) == 2
        store.close()


def test_bulk_insert_atomic():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        chunks = [{"text": f"chunk {i}", "file_path": "x.py"} for i in range(100)]
        n = store.add_chunks_bulk(chunks)
        assert n == 100
        assert store.count() == 100
        store.close()


def test_bulk_insert_idempotent():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        cid = "fixed-id-1"
        chunks = [
            {"chunk_id": cid, "text": "v1"},
            {"chunk_id": cid, "text": "v2"},  # duplicate
            {"chunk_id": cid, "text": "v3"},
        ]
        n = store.add_chunks_bulk(chunks)
        assert n == 1  # only first actually inserted
        row = store.get_chunk(cid)
        assert row.text == "v1"
        store.close()


def test_iter_all_ordered_by_created_at():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        import time
        for i in range(5):
            store.add_chunk(f"chunk-{i}")
            time.sleep(0.002)
        texts = [c.text for c in store.iter_all()]
        assert texts == [f"chunk-{i}" for i in range(5)]
        store.close()


def test_count_with_embeddings():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        store.add_chunk("a")
        store.add_chunk(
            "b", embedding=np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        )
        assert store.count() == 2
        assert store.count_with_embeddings() == 1
        store.close()


def test_update_embedding():
    with tempfile.TemporaryDirectory() as td:
        store = ChunkStore(Path(td) / "db")
        cid = store.add_chunk("text")  # no embedding yet
        vec = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        store.update_embedding(cid, vec)
        row = store.get_chunk(cid)
        np.testing.assert_array_almost_equal(row.embedding, vec, decimal=6)
        store.close()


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
