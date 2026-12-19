"""Build and load the search index: chunks.jsonl (for BM25) and a Chroma vector store."""
from __future__ import annotations

import json
import pathlib

from .chunking import Chunk, chunk_document

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "payments"


def load_documents(raw_dir: str | pathlib.Path) -> list[dict]:
    files = sorted(pathlib.Path(raw_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no articles in {raw_dir}; run scripts/fetch_corpus.py first")
    return [json.loads(f.read_text()) for f in files]


def read_chunks(path: str | pathlib.Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in pathlib.Path(path).read_text().splitlines() if line]


def get_encoder(model_name: str = MODEL_NAME):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)  # keep the footprint small on shared machines
    return SentenceTransformer(model_name)


def build_index(raw_dir="data/raw", out_dir="data/index", max_words=140, overlap=30,
                batch_size=32) -> int:
    import chromadb
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chunks: list[Chunk] = []
    for doc in load_documents(raw_dir):
        chunks.extend(chunk_document(doc, max_words, overlap))
    (out / "chunks.jsonl").write_text("\n".join(json.dumps(c.as_dict(), ensure_ascii=False) for c in chunks))

    encoder = get_encoder()
    client = chromadb.PersistentClient(path=str(out / "chroma"))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        emb = encoder.encode([c.embed_text for c in batch], normalize_embeddings=True,
                             show_progress_bar=False)
        col.add(ids=[c.chunk_id for c in batch], embeddings=emb.tolist(),
                documents=[c.text for c in batch],
                metadatas=[{"title": c.title, "section": c.section} for c in batch])
    return len(chunks)
