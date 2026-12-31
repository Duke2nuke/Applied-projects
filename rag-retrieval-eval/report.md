# RAG Retrieval Evaluation Report

Corpus: 24 documents | Golden queries: 30

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| tfidf-doc | 0.8667 | 0.9000 | 0.9333 | 0.9583 | 1.432 |
| bm25-doc | 0.8500 | 0.9333 | 0.9333 | 0.9444 | 0.069 |
| hybrid-doc | 0.8667 | 0.9000 | 0.9333 | 0.9583 | 1.062 |
| tfidf-chunk | 0.8667 | 0.9000 | 0.9333 | 0.9583 | 2.635 |
| bm25-chunk | 0.8500 | 0.9333 | 0.9333 | 0.9444 | 0.081 |
| lsa-doc | 0.8833 | 0.9167 | 0.9333 | 0.9548 | 0.716 |

Best by MRR: **tfidf-doc**

## Failures (best config, first relevant rank > 3)

- "rotating folds to estimate how stable a score is" relevant=['cross-validation'] first_relevant_rank=4 top3=['tfidf', 'precision-recall', 'data-leakage']
