"""A small BM25 (Okapi) implementation; no external dependency."""
from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in documents]
        self.doc_len = [sum(c.values()) for c in self.tf]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.doc_len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                s += self.idf[t] * f * (self.k1 + 1) / norm
            out.append(s)
        return out

    def top_k(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        return sorted(scored, key=lambda x: -x[1])[:k]
