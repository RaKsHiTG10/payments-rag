"""Retrieval evaluation: Recall@k and MRR per method, plus abstention quality.

Questions are split into dev and test. The abstention threshold is chosen on dev
and reported on test, so the headline numbers are not tuned on the data they use.
"""
from __future__ import annotations

import json
import pathlib

from .retrieve import Retriever


def load_questions(path="eval/questions.jsonl") -> list[dict]:
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


def ranked_titles(hits) -> list[str]:
    seen, out = set(), []
    for h in hits:
        if h.chunk.title not in seen:
            seen.add(h.chunk.title)
            out.append(h.chunk.title)
    return out


def retrieval_metrics(retriever: Retriever, questions: list[dict], method: str,
                      ks=(1, 3, 5), depth: int = 30) -> dict:
    qs = [q for q in questions if q["answerable"]]
    recalls = {k: 0 for k in ks}
    rr = 0.0
    for q in qs:
        titles = ranked_titles(retriever.search(q["question"], depth, method))
        gold = set(q["gold"])
        for k in ks:
            recalls[k] += any(t in gold for t in titles[:k])
        rank = next((i for i, t in enumerate(titles, 1) if t in gold), None)
        rr += 1.0 / rank if rank else 0.0
    n = len(qs)
    return {**{f"recall@{k}": recalls[k] / n for k in ks}, "mrr": rr / n, "n": n}


def top_similarities(retriever: Retriever, questions: list[dict]) -> list[tuple[float, bool]]:
    return [(max((h.dense_sim for h in retriever.dense(q["question"], 5)), default=0.0), q["answerable"])
            for q in questions]


def pick_threshold(scored: list[tuple[float, bool]]) -> float:
    """Threshold on top dense similarity that maximises balanced accuracy."""
    best_t, best = 0.0, -1.0
    for t in sorted({round(s, 3) for s, _ in scored}):
        ans = [s >= t for s, a in scored if a]
        una = [s < t for s, a in scored if not a]
        bal = (sum(ans) / max(len(ans), 1) + sum(una) / max(len(una), 1)) / 2
        if bal > best:
            best_t, best = t, bal
    return best_t


def abstention_metrics(scored: list[tuple[float, bool]], threshold: float) -> dict:
    ans = [s >= threshold for s, a in scored if a]
    una = [s < threshold for s, a in scored if not a]
    return {"threshold": threshold, "answered_when_answerable": sum(ans) / max(len(ans), 1),
            "abstained_when_unanswerable": sum(una) / max(len(una), 1),
            "n_answerable": len(ans), "n_unanswerable": len(una)}


def run(index_dir="data/index", questions_path="eval/questions.jsonl") -> dict:
    r = Retriever(index_dir)
    qs = load_questions(questions_path)
    dev = [q for q in qs if q["split"] == "dev"]
    test = [q for q in qs if q["split"] == "test"]
    report = {"retrieval": {}, "abstention": {}}
    for split_name, split in (("all", qs), ("test", test)):
        report["retrieval"][split_name] = {m: retrieval_metrics(r, split, m)
                                           for m in ("bm25", "dense", "hybrid")}
    t = pick_threshold(top_similarities(r, dev))
    report["abstention"] = {"chosen_on_dev": t,
                            "test": abstention_metrics(top_similarities(r, test), t)}
    return report
