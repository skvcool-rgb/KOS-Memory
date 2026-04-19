"""
Inline BM25 Okapi implementation.

Drop-in replacement for rank_bm25.BM25Okapi with same interface.
Used because pip install isn't available in current environment.

Formula (Robertson/Spärck-Jones 1994):
    score(q, d) = Σ_t IDF(t) · (f(t,d)·(k1+1)) / (f(t,d) + k1·(1 - b + b·|d|/avgdl))

Defaults match rank_bm25: k1=1.5, b=0.75.
"""
from __future__ import annotations

import math
import re
from collections import Counter


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercase word tokenizer."""
    return [m.lower() for m in _TOKEN_RE.findall(text)]


class BM25Okapi:
    """
    BM25 Okapi retrieval. Build once with tokenized corpus, query many times.
    """

    def __init__(
        self,
        corpus: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon

        self.corpus_size = len(corpus)
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (
            sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 0.0
        )

        # Per-doc term frequencies + doc frequencies
        self.doc_freqs: list[Counter] = [Counter(doc) for doc in corpus]

        # Document frequency (how many docs contain term)
        df: Counter = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1

        # IDF with Okapi-style smoothing
        self.idf: dict[str, float] = {}
        negative_idfs = []
        idf_sum = 0.0
        for term, freq in df.items():
            idf = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[term] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(term)

        # Floor negative and near-zero IDFs so tiny corpora still produce
        # meaningful rankings (otherwise terms appearing in exactly half the
        # corpus get IDF=0 and never contribute to scores).
        if self.corpus_size > 0:
            avg_idf = idf_sum / len(self.idf) if self.idf else 0.0
            eps = max(epsilon * avg_idf, 0.1)  # minimum 0.1 floor
            for term in negative_idfs:
                self.idf[term] = eps
            # Also floor near-zero IDFs (tiny-corpus case)
            for term, idf in list(self.idf.items()):
                if 0 <= idf < eps:
                    self.idf[term] = eps

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Return BM25 score for every doc in corpus."""
        scores = [0.0] * self.corpus_size
        for term in query_tokens:
            idf = self.idf.get(term, 0.0)
            if idf == 0.0:
                continue
            for i, freqs in enumerate(self.doc_freqs):
                f = freqs.get(term, 0)
                if f == 0:
                    continue
                dl = self.doc_lens[i]
                norm = 1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 1.0)
                scores[i] += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * norm)
        return scores

    def get_top_n(
        self, query_tokens: list[str], n: int = 10
    ) -> list[tuple[int, float]]:
        """Return (doc_index, score) pairs for top-n docs."""
        scores = self.get_scores(query_tokens)
        indexed = [(i, s) for i, s in enumerate(scores) if s > 0]
        indexed.sort(key=lambda x: -x[1])
        return indexed[:n]
