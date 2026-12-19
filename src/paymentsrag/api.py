"""FastAPI service: POST /ask returns an answer with numbered citations."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .generate import answer_question


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(4, ge=1, le=10)
    method: str = Field("hybrid", pattern="^(dense|bm25|hybrid)$")
    provider: str = Field("extractive", pattern="^(extractive|bedrock)$")


def create_app(retriever=None, min_similarity: float = 0.50) -> FastAPI:
    app = FastAPI(title="payments-rag", version="0.1.0")
    state = {"retriever": retriever}

    def get_retriever():
        if state["retriever"] is None:           # load lazily so import stays cheap
            from .retrieve import Retriever
            state["retriever"] = Retriever()
        return state["retriever"]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ask")
    def ask(req: AskRequest):
        r = get_retriever()
        hits = r.search(req.question, req.k, req.method)
        extra = {"encoder": r.encoder} if req.provider == "extractive" and hasattr(r, "encoder") else {}
        ans = answer_question(req.question, hits, req.provider, min_similarity, **extra)
        return {"answer": ans.text, "abstained": ans.abstained, "citations": ans.citations,
                "sources": [s for s in ans.sources if s["n"] in ans.citations]}

    return app


app = create_app()
