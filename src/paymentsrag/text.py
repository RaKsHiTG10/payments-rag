"""Tokenisation shared by BM25 and the extractive answerer."""
import re

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have how if in into is it its of on or "
    "that the their there these this to was were what when where which who why will with "
    "can does do did not than then they them used use using also such".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p.strip() for p in parts if p.strip()]
