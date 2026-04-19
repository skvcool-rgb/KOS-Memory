"""Tests for Sprint 2f — BM25 + FAISS index manager."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from kos_memory.index_manager import (
    BM25Index, FaissIndex, IndexManager, chunk_int_id, FAISS_AVAILABLE,
)
from kos_memory.bm25_inline import tokenize, BM25Okapi
from kos_memory import config


# ── BM25 inline ──────────────────────────────────────────
def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("one_word two3 FOUR") == ["one_word", "two3", "four"]


def test_bm25_okapi_basic():
    corpus = [
        tokenize("the quick brown fox jumps over the lazy dog"),
        tokenize("the quick red fox"),
        tokenize("python is a programming language"),
    ]
    bm25 = BM25Okapi(corpus)
    top = bm25.get_top_n(tokenize("quick fox"), n=3)
    # Doc 1 ("the quick red fox") should rank highest — short + both terms
    assert top[0][0] in (0, 1)


def test_bm25_empty_query():
    corpus = [tokenize("doc one"), tokenize("doc two")]
    bm25 = BM25Okapi(corpus)
    assert bm25.get_scores([]) == [0.0, 0.0]


def test_bm25_unknown_term():
    corpus = [tokenize("hello world")]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize("nonexistent"))
    assert scores == [0.0]


# ── BM25 index wrapper ───────────────────────────────────
def test_bm25_index_rebuild_and_search():
    idx = BM25Index()
    chunks = [
        ("id-1", "The quick brown fox"),
        ("id-2", "The lazy dog sleeps"),
        ("id-3", "Python programming language"),
    ]
    idx.rebuild(chunks)
    results = idx.search("brown fox", top_k=2)
    assert len(results) >= 1
    assert results[0][0] == "id-1"


def test_bm25_index_empty_corpus():
    idx = BM25Index()
    idx.rebuild([])
    assert idx.search("anything") == []


def test_bm25_index_persist():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bm25.pkl"
        idx = BM25Index()
        idx.rebuild([("id-1", "hello world"), ("id-2", "goodbye world")])
        idx.save(path)

        idx2 = BM25Index()
        idx2.load(path)
        results = idx2.search("hello", top_k=5)
        assert len(results) >= 1
        assert results[0][0] == "id-1"


# ── chunk_int_id ─────────────────────────────────────────
def test_chunk_int_id_deterministic():
    a = chunk_int_id("abc-123")
    b = chunk_int_id("abc-123")
    assert a == b


def test_chunk_int_id_different_uuids():
    a = chunk_int_id("uuid-1")
    b = chunk_int_id("uuid-2")
    assert a != b


def test_chunk_int_id_positive_int64():
    for uuid_str in ["x", "very-long-uuid-with-many-chars-here-12345"]:
        i = chunk_int_id(uuid_str)
        assert i > 0
        assert i < (1 << 63)


# ── FAISS index (IndexIDMap, I3) ─────────────────────────
if FAISS_AVAILABLE:
    def test_faiss_add_and_search():
        idx = FaissIndex()
        vecs = np.random.rand(5, config.EMBEDDING_DIM).astype(np.float32)
        ids = [f"chunk-{i}" for i in range(5)]
        idx.add(ids, vecs)
        assert idx.count() == 5

        # Search for vec[0]
        results = idx.search(vecs[0], top_k=3)
        assert results[0][0] == "chunk-0"

    def test_faiss_remove_then_search_no_shift():
        """I3 critical: remove must not shift subsequent IDs."""
        idx = FaissIndex()
        vecs = np.random.rand(10, config.EMBEDDING_DIM).astype(np.float32)
        ids = [f"chunk-{i}" for i in range(10)]
        idx.add(ids, vecs)
        assert idx.count() == 10

        # Remove chunk-5
        removed = idx.remove(["chunk-5"])
        assert removed == 1
        assert idx.count() == 9

        # Search for chunk-7's vector — should still return chunk-7
        results = idx.search(vecs[7], top_k=1)
        assert results[0][0] == "chunk-7", (
            f"IDs shifted! got {results[0][0]}, expected chunk-7"
        )

    def test_faiss_reject_wrong_dim():
        idx = FaissIndex()
        bad = np.random.rand(1, 100).astype(np.float32)
        try:
            idx.add(["x"], bad)
            assert False, "should reject wrong dim"
        except ValueError:
            pass

    def test_faiss_persist():
        """I2: atomic save + reload."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v.faiss"
            idx = FaissIndex()
            vecs = np.random.rand(3, config.EMBEDDING_DIM).astype(np.float32)
            idx.add(["a", "b", "c"], vecs)
            idx.save(path)
            assert path.exists()
            assert not Path(str(path) + ".tmp").exists()  # atomicity

            idx2 = FaissIndex()
            idx2.load(path)
            assert idx2.count() == 3
            results = idx2.search(vecs[1], top_k=1)
            assert results[0][0] == "b"

    def test_faiss_idempotent_add():
        """Adding same chunk_id twice doesn't duplicate."""
        idx = FaissIndex()
        vecs = np.random.rand(1, config.EMBEDDING_DIM).astype(np.float32)
        idx.add(["chunk-x"], vecs)
        idx.add(["chunk-x"], vecs)  # should replace, not duplicate
        assert idx.count() == 1

else:
    def test_faiss_unavailable_warning():
        print("[SKIP] faiss-cpu not installed")


# ── IndexManager ─────────────────────────────────────────
def test_index_manager_persist_and_reload():
    with tempfile.TemporaryDirectory() as td:
        m1 = IndexManager(td)
        chunks = [("id-1", "hello world"), ("id-2", "goodbye mars")]
        m1.rebuild_bm25(chunks)
        if FAISS_AVAILABLE:
            vecs = np.random.rand(2, config.EMBEDDING_DIM).astype(np.float32)
            m1.faiss_add(["id-1", "id-2"], vecs)
        m1.save_all()

        m2 = IndexManager(td)
        results = m2.search_bm25("hello", top_k=2)
        assert len(results) >= 1
        assert results[0][0] == "id-1"

        if FAISS_AVAILABLE:
            stats = m2.stats()
            assert stats["faiss_docs"] == 2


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
