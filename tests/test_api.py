from fastapi.testclient import TestClient

from paymentsrag.api import create_app
from paymentsrag.chunking import Chunk
from paymentsrag.retrieve import Hit


class FakeRetriever:
    def __init__(self, sim):
        self.sim = sim

    def search(self, query, k, method):
        c = Chunk("c1", "Open banking", "http://x", "Intro",
                  "Open banking lets a customer consent to a third party reading account data.")
        return [Hit(c, 1.0, self.sim)]


def test_health():
    assert TestClient(create_app(FakeRetriever(0.9))).get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_with_citation_and_source():
    r = TestClient(create_app(FakeRetriever(0.9))).post("/ask", json={"question": "what does open banking let a customer consent to"})
    body = r.json()
    assert r.status_code == 200 and not body["abstained"]
    assert body["citations"] == [1] and body["sources"][0]["title"] == "Open banking"


def test_ask_abstains_when_retrieval_is_weak():
    r = TestClient(create_app(FakeRetriever(0.1))).post("/ask", json={"question": "capital of Australia please"})
    assert r.json()["abstained"] is True and r.json()["sources"] == []


def test_ask_validates_input():
    client = TestClient(create_app(FakeRetriever(0.9)))
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "k": 99}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "method": "x"}).status_code == 422
