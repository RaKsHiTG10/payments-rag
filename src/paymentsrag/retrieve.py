"""Dense, BM25 and hybrid retrieval over the indexed chunks."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

from .bm25 import BM25
from .chunking import Chunk
from .fusion import rrf
from .index import COLLECTION, get_encoder, read_chunks


@dataclass
class Hit:
    chunk: Chunk
    score: float          # method-specific score (cosine, BM25 or RRF)
    dense_sim: float      # cosine similarity of the query to this chunk (0 if unknown)


class Retriever:
    def __init__(self, index_dir: str | pathlib.Path = "data/index"):
        import chromadb
        d = pathlib.Path(index_dir)
        self.chunks = read_chunks(d / "chunks.jsonl")
        self._pos = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25([c.embed_text for c in self.chunks])
        self.col = chromadb.PersistentClient(path=str(d / "chroma")).get_collection(COLLECTION)
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = get_encoder()
        return self._encoder

    def dense(self, query: str, k: int = 10) -> list[Hit]:
        emb = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        res = self.col.query(query_embeddings=emb.tolist(), n_results=k)
        hits = []
        for cid, dist in zip(res["ids"][0], res["distances"][0]):
            sim = 1.0 - dist
            hits.append(Hit(self.chunks[self._pos[cid]], sim, sim))
        return hits

    def sparse(self, query: str, k: int = 10) -> list[Hit]:
        return [Hit(self.chunks[i], s, 0.0) for i, s in self.bm25.top_k(query, k)]

    def hybrid(self, query: str, k: int = 10, pool: int = 30) -> list[Hit]:
        d, s = self.dense(query, pool), self.sparse(query, pool)
        sims = {h.chunk.chunk_id: h.dense_sim for h in d}
        rankings = [[self._pos[h.chunk.chunk_id] for h in d],
                    [self._pos[h.chunk.chunk_id] for h in s]]
        out = []
        for idx, score in rrf(rankings, top=k):
            c = self.chunks[idx]
            out.append(Hit(c, score, sims.get(c.chunk_id, 0.0)))
        return out

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[Hit]:
        return {"dense": self.dense, "bm25": self.sparse, "hybrid": self.hybrid}[method](query, k)
