"""Reciprocal Rank Fusion: merge ranked lists without tuning score scales."""
from __future__ import annotations


def rrf(rankings: list[list[int]], k: int = 60, top: int | None = None) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return fused[:top] if top else fused
