"""Tests for Sprint 2b — contextual summarizer."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kos_memory.summarizer import (
    _cache_key, _load_cache, _save_cache_atomic, _fallback_summary,
    contextualize_chunk, SummaryEntry,
)


def test_cache_key_stable():
    """S1/S6: same path + content → same key."""
    k1 = _cache_key("C:/some/path.py", "content")
    k2 = _cache_key("C:/some/path.py", "content")
    assert k1 == k2


def test_cache_key_differs_on_content_change():
    """S1 fix: edit a file → new key → fresh summary."""
    k1 = _cache_key("C:/some/path.py", "original content")
    k2 = _cache_key("C:/some/path.py", "edited content")
    assert k1 != k2, "cache should invalidate on content change"


def test_cache_key_differs_on_path_change():
    k1 = _cache_key("C:/path/a.py", "content")
    k2 = _cache_key("C:/path/b.py", "content")
    assert k1 != k2


def test_path_normalization_windows_case():
    """S6: c:/ and C:\\ should produce same key."""
    k1 = _cache_key("C:/Some/Path.py", "content")
    k2 = _cache_key("c:\\some\\path.py", "content")
    assert k1 == k2, "path normalization must collapse casing + separators"


def test_atomic_write():
    """S2: cache survives via os.replace()."""
    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "summaries.json"
        _save_cache_atomic(cache_file, {"key1": {"summary": "hello"}})
        loaded = _load_cache(cache_file)
        assert loaded == {"key1": {"summary": "hello"}}


def test_atomic_write_overwrites_cleanly():
    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "summaries.json"
        _save_cache_atomic(cache_file, {"k1": {"s": "v1"}})
        _save_cache_atomic(cache_file, {"k2": {"s": "v2"}})
        loaded = _load_cache(cache_file)
        assert loaded == {"k2": {"s": "v2"}}
        # Verify no .tmp left behind
        assert not (Path(td) / "summaries.json.tmp").exists()


def test_load_cache_missing_file_returns_empty():
    loaded = _load_cache(Path("/nonexistent/xyz.json"))
    assert loaded == {}


def test_load_cache_corrupt_returns_empty():
    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "summaries.json"
        cache_file.write_text("{ invalid json", encoding="utf-8")
        loaded = _load_cache(cache_file)
        assert loaded == {}


def test_fallback_summary_short_content():
    text = "def foo(): pass"
    result = _fallback_summary(text)
    assert "Auto-excerpt" in result
    assert "foo" in result


def test_fallback_summary_empty():
    result = _fallback_summary("")
    assert "Empty" in result


def test_fallback_summary_truncates():
    long = "x" * 500
    result = _fallback_summary(long, max_chars=50)
    assert len(result) < 80


def test_contextualize_chunk_basic():
    chunk = "def x(): pass"
    out = contextualize_chunk(chunk, "C:/path/auth.py", "Handles JWT")
    assert "File: auth.py" in out
    assert "Summary: Handles JWT" in out
    assert "def x(): pass" in out
    assert out.endswith(chunk)


def test_contextualize_chunk_with_all_fields():
    out = contextualize_chunk(
        "body", "auth.py", "Auth logic",
        session_id="s123456789", date="2026-04-18",
    )
    assert "File: auth.py" in out
    assert "Summary: Auth logic" in out
    assert "Date: 2026-04-18" in out
    assert "Session: s1234567" in out  # truncated to 8


def test_summary_entry_roundtrip():
    entry = SummaryEntry(
        path_normalized="c:/x.py", content_sha256="abc123",
        summary="test", generated_at="2026-04-18", model="haiku-4-5",
    )
    d = entry.to_dict()
    restored = SummaryEntry.from_dict(d)
    assert restored.summary == "test"
    assert restored.content_sha256 == "abc123"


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
