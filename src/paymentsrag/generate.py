"""Answer generation with citations.

Two providers share one contract: every answer cites the numbered sources it used,
and the system abstains when retrieval is not confident.

* ``extractive``: no model needed; returns the best-matching sentences, so it is
  faithful by construction.
* ``bedrock``: Claude on Amazon Bedrock, told to use only the numbered context.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .retrieve import Hit
from .text import split_sentences, tokenize

ABSTAIN_TEXT = "I could not find this in the indexed documents."
SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite the passages you use as [1], [2]. If the context does not contain the answer, "
    f"reply exactly: {ABSTAIN_TEXT} Do not use outside knowledge."
)


@dataclass
class Answer:
    text: str
    citations: list[int] = field(default_factory=list)
    abstained: bool = False
    sources: list[dict] = field(default_factory=list)


def _sources(hits: list[Hit]) -> list[dict]:
    return [{"n": i + 1, "title": h.chunk.title, "section": h.chunk.section, "url": h.chunk.url,
             "text": h.chunk.text} for i, h in enumerate(hits)]


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({h.chunk.title} - {h.chunk.section})\n{h.chunk.text}"
                      for i, h in enumerate(hits))
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer with citations:"


def extractive_answer(question: str, hits: list[Hit], n_sentences: int = 2, encoder=None,
                      min_sentence_sim: float = 0.25) -> Answer:
    """Pick the sentences that best match the question.

    With an ``encoder`` sentences are ranked by embedding similarity; without one a
    word-overlap score is used (handy for tests and for running with no model).
    """
    cands: list[tuple[int, str]] = []
    for i, h in enumerate(hits):
        cands.extend((i, s) for s in split_sentences(h.chunk.text) if tokenize(s))
    if not cands:
        return Answer(ABSTAIN_TEXT, abstained=True)
    if encoder is not None:
        import numpy as np
        vecs = encoder.encode([question] + [s for _, s in cands], normalize_embeddings=True,
                              show_progress_bar=False)
        sims = (vecs[1:] @ vecs[0]).tolist()
    else:
        q = set(tokenize(question))
        sims = [len(q & set(tokenize(s))) / (len(q) ** 0.5 * len(set(tokenize(s))) ** 0.5 + 1e-9)
                for _, s in cands]
    ranked = sorted(zip(sims, range(len(cands))), reverse=True)[:n_sentences]
    ranked = [(sim, j) for sim, j in ranked if sim >= min_sentence_sim]
    if not ranked:
        return Answer(ABSTAIN_TEXT, abstained=True)
    ranked.sort(key=lambda x: x[1])          # keep source order so the answer reads naturally
    text = " ".join(f"{cands[j][1]} [{cands[j][0] + 1}]" for _, j in ranked)
    return Answer(text, sorted({cands[j][0] + 1 for _, j in ranked}), False, _sources(hits))


def verify_citations(answer: str, n_sources: int) -> list[int]:
    """Return cited source numbers; raise if the model cites a passage that does not exist."""
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer)})
    bad = [c for c in cited if not 1 <= c <= n_sources]
    if bad:
        raise ValueError(f"answer cites missing sources: {bad}")
    return cited


def bedrock_answer(question: str, hits: list[Hit], client=None, model_id: str | None = None) -> Answer:
    if client is None:
        import boto3
        client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
    model_id = model_id or os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-20250514-v1:0")
    resp = client.converse(
        modelId=model_id,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": build_prompt(question, hits)}]}],
        inferenceConfig={"maxTokens": 400, "temperature": 0.0},
    )
    text = resp["output"]["message"]["content"][0]["text"].strip()
    if text.startswith(ABSTAIN_TEXT):
        return Answer(ABSTAIN_TEXT, abstained=True)
    return Answer(text, verify_citations(text, len(hits)), False, _sources(hits))


def answer_question(question: str, hits: list[Hit], provider: str = "extractive",
                    min_similarity: float = 0.0, **kw) -> Answer:
    """Abstain when the best chunk is not similar enough to the question."""
    if not hits or max(h.dense_sim for h in hits) < min_similarity:
        return Answer(ABSTAIN_TEXT, abstained=True)
    if provider == "extractive":
        return extractive_answer(question, hits, encoder=kw.get("encoder"))
    if provider == "bedrock":
        return bedrock_answer(question, hits, **kw)
    raise ValueError(f"unknown provider: {provider}")
