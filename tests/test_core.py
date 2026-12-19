import json
import pathlib

import pytest

from paymentsrag.bm25 import BM25
from paymentsrag.chunking import Chunk, chunk_document, chunk_words, split_sections
from paymentsrag.evaluate import abstention_metrics, pick_threshold, ranked_titles
from paymentsrag.fusion import rrf
from paymentsrag.generate import (ABSTAIN_TEXT, answer_question, bedrock_answer, build_prompt,
                                  extractive_answer, verify_citations)
from paymentsrag.retrieve import Hit


def make_hit(text, title="Doc", section="Intro", sim=0.8):
    return Hit(Chunk("c0", title, "http://x", section, text), 1.0, sim)


# ---------- chunking ----------
def test_chunks_end_on_sentence_boundaries_and_overlap():
    text = " ".join(f"Sentence number {i} is about payments and banks." for i in range(40))
    chunks = chunk_words(text, max_words=50, overlap=16)
    assert len(chunks) > 3
    assert all(c.endswith(".") for c in chunks)
    # the tail of one chunk is repeated at the start of the next
    assert chunks[0].split(". ")[-1] in chunks[1]


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_words("A b c.", max_words=10, overlap=10)


def test_long_sentence_is_split_by_words():
    chunks = chunk_words("word " * 300 + ".", max_words=100, overlap=10)
    assert all(len(c.split()) <= 100 for c in chunks)


def test_sections_skip_references_and_keep_intro():
    doc = "Lead paragraph.\n== History ==\nThe past.\n== References ==\nCite 1\n"
    names = [n for n, _ in split_sections(doc)]
    assert names == ["Introduction", "History"]


def test_chunk_document_carries_title_section_and_ids():
    body = " ".join(f"Fact {i} about settlement and clearing of payments between banks." for i in range(30))
    doc = {"title": "Test Doc", "url": "http://t", "text": f"Intro text. {body}\n== Part ==\n{body}"}
    chunks = chunk_document(doc, max_words=60, overlap=15)
    assert {c.section for c in chunks} == {"Introduction", "Part"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].embed_text.startswith("Test Doc: ")


# ---------- BM25 and fusion ----------
def test_bm25_ranks_the_matching_document_first():
    docs = ["cats sit on mats", "card payments settle through the acquiring bank", "dogs chase balls"]
    top = BM25(docs).top_k("acquiring bank settlement of card payments", 3)
    assert top[0][0] == 1


def test_bm25_ignores_documents_with_no_query_terms():
    assert BM25(["alpha beta", "gamma delta"]).top_k("omega", 5) == []


def test_rrf_rewards_agreement_between_rankers():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [i for i, _ in fused][:2] == [1, 3]
    assert {i for i, _ in fused} == {1, 2, 3, 4}


# ---------- generation ----------
def test_extractive_answer_cites_the_chunk_it_used():
    hits = [make_hit("Chargebacks return money to the cardholder. Weather is nice today."),
            make_hit("Interchange fees go to the issuing bank.", title="Interchange")]
    ans = extractive_answer("what returns money to the cardholder in a chargeback", hits, n_sentences=1)
    assert not ans.abstained and ans.citations == [1] and "[1]" in ans.text


def test_extractive_abstains_without_overlap():
    ans = extractive_answer("zebra migration routes", [make_hit("Cards are processed by banks.")])
    assert ans.abstained and ans.text == ABSTAIN_TEXT


def test_low_similarity_triggers_abstention_before_generation():
    ans = answer_question("anything", [make_hit("Cards.", sim=0.1)], min_similarity=0.5)
    assert ans.abstained


def test_verify_citations_rejects_missing_sources():
    assert verify_citations("Yes [1] and [2].", 2) == [1, 2]
    with pytest.raises(ValueError):
        verify_citations("See [3].", 2)


class StubBedrock:
    def __init__(self, text):
        self.text, self.calls = text, []

    def converse(self, **kw):
        self.calls.append(kw)
        return {"output": {"message": {"content": [{"text": self.text}]}}}


def test_bedrock_answer_sends_context_and_checks_citations():
    hits = [make_hit("Tokenization swaps card numbers for tokens.")]
    stub = StubBedrock("It swaps card numbers for tokens [1].")
    ans = bedrock_answer("what does tokenization do", hits, client=stub, model_id="m")
    assert ans.citations == [1] and not ans.abstained
    sent = stub.calls[0]
    assert "ONLY the numbered context" in sent["system"][0]["text"]
    assert "[1] (Doc - Intro)" in build_prompt("q", hits)


def test_bedrock_abstention_is_passed_through():
    ans = bedrock_answer("q", [make_hit("x")], client=StubBedrock(ABSTAIN_TEXT), model_id="m")
    assert ans.abstained


def test_bedrock_invented_citation_is_an_error():
    with pytest.raises(ValueError):
        bedrock_answer("q", [make_hit("x")], client=StubBedrock("Made up [7]."), model_id="m")


# ---------- evaluation helpers ----------
def test_ranked_titles_dedupes_in_order():
    hits = [make_hit("a", "A"), make_hit("b", "B"), make_hit("c", "A")]
    assert ranked_titles(hits) == ["A", "B"]


def test_threshold_separates_answerable_from_unanswerable():
    scored = [(0.8, True), (0.7, True), (0.6, True), (0.2, False), (0.3, False)]
    t = pick_threshold(scored)
    m = abstention_metrics(scored, t)
    assert m["answered_when_answerable"] == 1 and m["abstained_when_unanswerable"] == 1


def test_question_file_is_well_formed():
    rows = [json.loads(l) for l in pathlib.Path("eval/questions.jsonl").read_text().splitlines() if l]
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["split"] in {"dev", "test"} for r in rows)
    assert all(r["gold"] for r in rows if r["answerable"])
    assert all(not r["gold"] for r in rows if not r["answerable"])
    assert {r["split"] for r in rows if not r["answerable"]} == {"dev", "test"}
