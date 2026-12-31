# RAG Retrieval Evaluation — TF-IDF vs BM25 vs Hybrid

A retrieval-only evaluation harness for RAG systems. It does not
generate answers. It measures whether the right document is retrieved
at all, because if the relevant passage is not in the top-k, no
generator can recover the answer from context it never saw.

Earlier projects in this repo built the pipeline (Day 10 local RAG
Q&A, Day 16 LangGraph agent) and measured chunking alone (Day 34).
This is the upgrade: multiple retrievers and chunking compared
fairly on one golden set, with failure analysis. It is not a
production RAG system and makes no such claim.

## Problem

Teams often tune prompts and models while retrieval silently drops
the answer. Measuring recall@k and MRR per retriever configuration,
before any generation, shows which layer is actually failing.

## Approach

- **Corpus**: 24 short documents about ML engineering topics
  (evaluation, serving, leakage, drift, quantization, retrieval
  itself), written for this project and stored in `corpus.json`.
- **Golden set**: 30 queries in `queries.json`, each with known
  relevant document ids. Several are deliberate paraphrases with
  little word overlap ("confidence scores that lie about certainty"
  → calibration), and four have two relevant documents.
- **Configurations**, all on the same corpus and queries:
  TF-IDF cosine over documents, BM25 implemented from scratch
  (term-frequency saturation, length normalisation, IDF), a hybrid
  using reciprocal-rank fusion, and TF-IDF / BM25 over sentence
  chunks (max 35 words) mapped back to documents, and an LSA
  retriever (TF-IDF plus truncated SVD) as a cheap latent-semantic
  step beyond pure lexical matching, with no embedding download.
- **Metrics**: recall@1/3/5, MRR, mean latency per query, and a
  failure list for the best configuration. Note recall@1 cannot
  reach 1.0 here: queries with two relevant documents cap at 0.5
  for k=1, which is correct behaviour for the metric.
- No LLM calls, no API keys, no downloads.

## How to run

```bash
pip install -r requirements.txt
python3 retrieval_eval.py           # writes report.json + report.md
python3 retrieval_eval.py --query "how do I stop data leakage"
python3 -m unittest -v              # 7 tests
```

## Measured results (actual run, 31 Dec 2026)

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| tfidf-doc | 0.8667 | 0.9000 | 0.9333 | 0.9583 | 1.432 |
| bm25-doc | 0.8500 | 0.9333 | 0.9333 | 0.9444 | 0.069 |
| hybrid-doc | 0.8667 | 0.9000 | 0.9333 | 0.9583 | 1.062 |
| tfidf-chunk | 0.8667 | 0.9000 | 0.9333 | 0.9583 | 2.635 |
| bm25-chunk | 0.8500 | 0.9333 | 0.9333 | 0.9444 | 0.081 |
| lsa-doc | 0.8833 | 0.9167 | 0.9333 | 0.9548 | 0.716 |

Failure analysis, best config (tfidf-doc): one query ranks its
relevant document below the top 3 — "rotating folds to estimate how
stable a score is" should retrieve cross-validation but ranks it
4th, behind tfidf, precision-recall and data-leakage. The query
shares almost no vocabulary with the document ("folds", "rotating"
never appear in it), which is exactly the lexical-retrieval failure
mode embeddings exist to fix.

**Reading**: TF-IDF and the hybrid tie on MRR (0.9583); LSA has the
best recall@1 (0.8833) but slightly lower MRR (0.9548), so latent
semantics helps some paraphrases and hurts others at this corpus
size. BM25 has better recall@3 (0.9333 vs 0.9000) and is by far the
fastest per query on this corpus. Chunking changed nothing because these
documents are already short — chunking earns its keep on long
documents, and this corpus cannot prove that either way. Latency is
machine-dependent; relative order is the point.

## Limitations (honest)

- The corpus and queries were written by the same author, so the
  scores are optimistic compared with a real user query log. This
  proves the evaluation method, not a production retrieval score.
- No neural embedding model is compared; LSA is only a cheap
  latent-semantic approximation, and the one clear failure is a
  synonym gap a real embedding model would likely fix.
- 24 documents and 30 queries is small; differences of one query
  move recall by about 0.03, so config rankings here are indicative,
  not conclusive.
- Relevance is binary and hand-labelled by one person; real systems
  need graded relevance and multiple annotators.
- No answer-quality evaluation. Retrieval is measured in isolation,
  deliberately.

## 2-minute interview explainer

"I evaluated the retrieval layer of a RAG system on its own, because
that is where answers are usually lost. I built a 24-document corpus
on ML engineering topics and 30 golden queries with known relevant
documents, including paraphrases with almost no word overlap. Then I
compared six configurations fairly: TF-IDF, BM25 which I implemented
from scratch, a reciprocal-rank-fusion hybrid, both retrievers over
sentence chunks, and an LSA latent-semantic retriever. TF-IDF and
hybrid tied on MRR at 0.958, LSA had the best recall at 1, BM25 had
better recall at 3 and was much faster, and chunking made no
difference because the documents are already short. The failure
analysis is the part I like: one query about rotating folds ranked
cross-validation fourth because they share almost no vocabulary,
which shows exactly where lexical retrieval breaks and embeddings
help. Limits: I wrote both corpus and queries, so scores are
optimistic, and no neural embeddings."
