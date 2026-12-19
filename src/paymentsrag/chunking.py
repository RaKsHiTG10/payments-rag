"""Split Wikipedia plain-text articles into overlapping, section-aware chunks."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

SKIP_SECTIONS = {"see also", "references", "external links", "further reading",
                 "notes", "bibliography", "footnotes", "sources"}
from .text import split_sentences

_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")


@dataclass
class Chunk:
    chunk_id: str
    title: str
    url: str
    section: str
    text: str

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def embed_text(self) -> str:
        """Text shown to the embedding model: the context travels with the chunk."""
        head = self.title if self.section == "Introduction" else f"{self.title} - {self.section}"
        return f"{head}: {self.text}"


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section_title, body) pairs; the lead paragraph is 'Introduction'."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in text.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            sections.append((m.group(2), []))
        elif line.strip():
            sections[-1][1].append(line.strip())
    return [(name, " ".join(body)) for name, body in sections
            if body and name.lower() not in SKIP_SECTIONS]


def chunk_words(text: str, max_words: int = 140, overlap: int = 30) -> list[str]:
    """Pack whole sentences into chunks of about ``max_words``.

    Chunks never end mid-sentence. The last sentences of a chunk (up to ``overlap``
    words) are repeated at the start of the next one, so a fact that straddles a
    boundary is still retrievable. A sentence longer than ``max_words`` is split by words.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    sentences: list[str] = []
    for s in split_sentences(text):
        w = s.split()
        if len(w) <= max_words:
            sentences.append(s)
        else:  # very long run-on sentence: fall back to word windows
            step = max_words - overlap
            sentences.extend(" ".join(w[i:i + max_words]) for i in range(0, len(w), step))
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_words = 0
    for s in sentences:
        n = len(s.split())
        if cur and cur_words + n > max_words:
            chunks.append(cur)
            keep: list[str] = []
            kept = 0
            for prev in reversed(cur):          # carry the tail forward as overlap
                pw = len(prev.split())
                if kept + pw > overlap:
                    break
                keep.insert(0, prev)
                kept += pw
            cur, cur_words = keep, kept
        cur.append(s)
        cur_words += n
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)
    return [" ".join(c) for c in chunks]


def chunk_document(doc: dict, max_words: int = 140, overlap: int = 30,
                   min_words: int = 25) -> list[Chunk]:
    chunks: list[Chunk] = []
    slug = re.sub(r"\W+", "-", doc["title"].lower()).strip("-")
    for section, body in split_sections(doc["text"]):
        for piece in chunk_words(body, max_words, overlap):
            if len(piece.split()) < min_words:
                continue
            chunks.append(Chunk(f"{slug}-{len(chunks):04d}", doc["title"], doc["url"], section, piece))
    return chunks
