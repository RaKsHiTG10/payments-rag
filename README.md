# payments-rag

A small retrieval-augmented question answering system over public articles about payments
(UPI, NEFT, RTGS, chargebacks, tokenization, PCI DSS, 3-D Secure, EMV and more).

The point of the project is not the demo. It is the **evaluation**: every design choice
(hybrid retrieval, sentence-aware chunks, abstention) is measured against a labelled question set,
and the weak spots are reported below.

```
question
   |
   +--> dense search (MiniLM embeddings in Chroma) --+
   |                                                 +--> Reciprocal Rank Fusion --> top-k chunks
   +--> BM25 keyword search -------------------------+                                  |
                                                                       similarity below threshold?
                                                                            |yes              |no
                                                                       abstain            answer with [n] citations
                                                                                  (extractive, or Claude on Bedrock)
```

## Results

44 answerable and 8 unanswerable questions in [`eval/questions.jsonl`](eval/questions.jsonl), split into
dev and test halves. Gold label = the source article that contains the answer. Retrieval is scored on
articles (a hit on any chunk of the right article counts).

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.73 | 0.86 | 0.98 | 0.82 |
| Dense | 0.55 | 0.86 | 0.91 | 0.68 |
| **Hybrid (RRF)** | 0.66 | **0.95** | **0.98** | 0.80 |

*All 44 answerable questions. On the 22-question test half: BM25 R@3 0.77, dense 0.86, hybrid 0.95.*

**Abstention.** Off-topic questions should get "I could not find this", not a made-up answer. The
threshold on the top dense similarity was chosen on the dev half (0.497) and applied to the test half:
**22 of 22** answerable questions were answered and **4 of 4** unanswerable ones were refused.
Four is a small number, so treat this as a sanity check, not a guarantee.

Reproduce with `python -m paymentsrag eval` (writes the numbers above; a saved copy is in `eval/results.json`).

### What the numbers say

* Hybrid beats either method alone at Recall@3 (0.95 against 0.86 for both). That is the setting that
  matters when the top three chunks go to a language model.
* BM25 is a strong baseline here, and better than dense at Recall@1 on the full set. My questions
  often reuse words from the articles, which favours keyword search. Looser, conversational
  questions would likely favour dense search more.
* Hybrid misses at k=3: a UPI question (found at rank 4, the article is long and crowds the results)
  and a SWIFT question about the bank identifier code (not in the top 30; the article words it very
  differently from the question).

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=src                 # the package lives under src/
python scripts/fetch_corpus.py        # download 22 Wikipedia articles into data/raw
python -m paymentsrag build           # chunk + embed -> data/index  (~820 chunks, about 2 minutes on CPU)
python -m paymentsrag ask "What are the three stages of money laundering?"
python -m paymentsrag eval
python -m paymentsrag serve           # POST /ask on http://127.0.0.1:8000
pytest                                # 22 tests, no model or network needed
```

Example:

```
$ python -m paymentsrag ask "Which law forces banks to share account data with licensed third parties?"
In the United Kingdom, the Competition and Markets Authority required the nine largest banks to open
their data to licensed providers from January 2018. [1] Under open banking, a customer can consent to
a third party reading their account information or making payments from their account. [2]
  [1] Open banking - Introduction  https://en.wikipedia.org/wiki/Open_banking
  [2] Open banking - Introduction  https://en.wikipedia.org/wiki/Open_banking
$ python -m paymentsrag ask "What is the capital city of Australia?"
I could not find this in the indexed documents.
```

To generate fuller answers with Claude on Amazon Bedrock: `--provider bedrock` (set `AWS_REGION` and
`BEDROCK_MODEL_ID`). The model is told to use only the numbered context and to cite it; an answer that
cites a passage that does not exist is rejected.

## Design choices

* **Sentence-aware chunks (about 140 words, 30 words of overlap).** My first version cut chunks mid-sentence
  and the answers read badly, so chunks now always end at a sentence boundary.
* **Section titles travel with the chunk.** The text that is embedded is `Title - Section: text`, so a chunk
  about "Liability" still knows it is about 3-D Secure.
* **Reciprocal Rank Fusion** instead of a weighted score. BM25 and cosine scores live on different scales;
  ranks do not, and RRF needs no tuning.
* **Abstain before generating.** If the best chunk is not similar enough to the question, the system says
  so. This is cheaper and safer than asking a model to refuse.
* **Extractive answers by default.** The default answerer returns the sentences that best match the question,
  ranked by embedding similarity, so it cannot invent facts and needs no API key.

## Limitations

* Small corpus (22 articles) and a question set I wrote myself, so the numbers are optimistic compared with
  real user questions.
* Gold labels are at article level; an answer found in a different, equally correct article counts as a miss.
* The Bedrock answerer is implemented and unit-tested against a stub client. I have not run it against the
  live service for this repository, so no generation-quality numbers are reported.
* No reranker. A cross-encoder over the top 20 is the obvious next step for the Recall@1 gap.

## Layout

```
src/paymentsrag/   chunking, bm25, fusion, index, retrieve, generate, evaluate, api, cli
scripts/           fetch_corpus.py
eval/              questions.jsonl, results.json
tests/             22 tests
```

## Data and licence

Article text comes from Wikipedia and is available under CC BY-SA 4.0; each answer links to its source
article. The corpus is downloaded by the script and is not stored in this repository. Code: MIT.
