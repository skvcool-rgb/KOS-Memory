"""
Sprint 2b: Contextual summarizer.

For each ingested file, produces a 1-sentence summary via Claude Haiku API
and caches it. Summaries get prepended to every chunk from that file
(Anthropic Contextual Retrieval pattern, ~35% quality boost).

Bug fixes applied:
  - S1 (MUST-FIX): cache keyed on content_hash, not path → no stale summaries on edit
  - S2 (MUST-FIX): atomic write via os.replace()
  - S3 (MUST-FIX): lazy Anthropic client init → CLI works without API key for local-only paths
  - S4 (SHOULD-FIX): retry with exponential backoff + fallback to first-150-chars summary
  - S5 (polish):   Claude Haiku 4.5 (current generation)
  - S6 (MUST-FIX): path normalization before hashing
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config

# ── S5: current Haiku model ────────────────────────────────
HAIKU_MODEL = "claude-haiku-4-5"
FALLBACK_MODELS = ["claude-3-5-haiku-20241022", "claude-3-haiku-20240307"]

# Retry config (S4)
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0

# ── S3: lazy client ────────────────────────────────────────
_client = None
_client_error: str | None = None


def _get_client():
    """Lazy-init Anthropic client. Returns None if no API key available."""
    global _client, _client_error
    if _client is not None:
        return _client
    if _client_error:
        return None
    try:
        import anthropic
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        return _client
    except Exception as e:
        _client_error = str(e)
        return None


# ── Cache helpers ──────────────────────────────────────────
@dataclass
class SummaryEntry:
    path_normalized: str
    content_sha256: str
    summary: str
    generated_at: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_normalized": self.path_normalized,
            "content_sha256": self.content_sha256,
            "summary": self.summary,
            "generated_at": self.generated_at,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SummaryEntry":
        return cls(
            path_normalized=d["path_normalized"],
            content_sha256=d["content_sha256"],
            summary=d["summary"],
            generated_at=d.get("generated_at", ""),
            model=d.get("model", ""),
        )


def _cache_key(file_path: str, content: str) -> str:
    """S1 + S6: key on sha256(normalized_path + content)[:16]."""
    normalized = config.normalize_path(file_path)
    key_material = (normalized + "\n" + content).encode("utf-8")
    return hashlib.sha256(key_material).hexdigest()[:16]


def _load_cache(cache_file: Path) -> dict[str, dict[str, Any]]:
    if not cache_file.exists():
        return {}
    try:
        with cache_file.open(encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache_atomic(cache_file: Path, cache: dict[str, dict[str, Any]]) -> None:
    """S2: write via temp + os.replace()."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    os.replace(tmp, cache_file)


# ── Fallback summary (S4) ──────────────────────────────────
def _fallback_summary(content: str, max_chars: int = 150) -> str:
    """Graceful degradation when LLM unreachable."""
    first = content.strip()[:max_chars]
    first = first.replace("\n", " ").strip()
    if not first:
        return "Empty or whitespace-only file"
    return f"[Auto-excerpt] {first}"


# ── Core API: get_summary ──────────────────────────────────
def get_summary(
    file_path: str,
    content: str,
    cache_file: Path,
    max_content_sample: int = 4000,
) -> SummaryEntry:
    """
    Return cached summary if content hash matches, else generate via Haiku.
    Falls back to auto-excerpt on network/API failure.
    """
    key = _cache_key(file_path, content)
    cache = _load_cache(cache_file)

    if key in cache:
        return SummaryEntry.from_dict(cache[key])

    summary, model_used = _generate_summary(content[:max_content_sample])

    entry = SummaryEntry(
        path_normalized=config.normalize_path(file_path),
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        summary=summary,
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        model=model_used,
    )
    cache[key] = entry.to_dict()
    _save_cache_atomic(cache_file, cache)
    return entry


def _generate_summary(content: str) -> tuple[str, str]:
    """
    Call Haiku API with retry. Return (summary, model_used).
    Falls back to auto-excerpt if all retries fail (S4).
    """
    client = _get_client()
    if client is None:
        return _fallback_summary(content), "fallback_no_client"

    models_to_try = [HAIKU_MODEL] + FALLBACK_MODELS
    last_error = None

    for model in models_to_try:
        for attempt in range(MAX_RETRIES):
            try:
                resp = client.messages.create(
                    model=model,
                    max_tokens=80,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Generate a single, concise sentence (<= 20 words) "
                                "describing what this file does or contains. "
                                "Return ONLY the sentence, no preamble or quotes.\n\n"
                                "---\n"
                                f"{content}"
                            ),
                        }
                    ],
                )
                if resp.content and len(resp.content) > 0:
                    text = resp.content[0].text.strip()
                    # Clean up common LLM artifacts
                    text = text.strip('"').strip("'").strip()
                    if text:
                        return text, model
            except Exception as e:
                last_error = e
                # Retry only on transient errors (429, 5xx)
                err_str = str(e).lower()
                if any(s in err_str for s in ["429", "503", "502", "timeout", "connection"]):
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_BASE_DELAY * (2 ** attempt))
                        continue
                # Non-retryable → try next model
                break

    # All models/retries exhausted → fallback
    return _fallback_summary(content), f"fallback_last_error:{type(last_error).__name__}"


def contextualize_chunk(
    chunk_text: str,
    file_path: str,
    summary: str,
    session_id: str | None = None,
    date: str | None = None,
) -> str:
    """
    Prepend metadata header to a chunk for better retrieval.
    Format: [File: X | Summary: Y | Date: Z | Session: S]
    """
    header_parts = [f"File: {Path(file_path).name}"]
    if summary:
        header_parts.append(f"Summary: {summary}")
    if date:
        header_parts.append(f"Date: {date}")
    if session_id:
        header_parts.append(f"Session: {session_id[:8]}")
    header = "[" + " | ".join(header_parts) + "]"
    return header + "\n" + chunk_text
