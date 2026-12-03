# Day 38 — extractive-summarizer: TF-IDF + MMR Text Summarization (Day B: AI/ML Python)

An extractive summarizer: given a document, it picks the few sentences that
best represent the whole text. It scores each sentence by TF-IDF cosine
similarity to the document centroid (how "central" it is), then selects
greedily with **Maximal Marginal Relevance (MMR)** — relevance minus
redundancy — so the summary does not repeat the same point three times.
ROUGE-1 and ROUGE-L are implemented from scratch for evaluation.

## What it does

`summarizer.py` — the summarizer and the ROUGE metrics:

- `split_sentences()` — regex splitter that keeps common abbreviations
  (`Dr.`, `e.g.`, …) intact.
- `summarize(text, n_sentences=3, lambda_mmr=0.7)` — TF-IDF over sentences
  (sklearn, English stop words), relevance = cosine similarity to the
  document centroid, MMR greedy selection, output in original document order.
  `lambda_mmr=1.0` ignores redundancy; `0.0` only avoids repeats.
- `lead_baseline()` — the classic strong baseline: the first N sentences.
- `rouge_1_f1()` / `rouge_l_f1()` — ROUGE from scratch (unigram overlap;
  longest-common-subsequence for ROUGE-L).

`evaluate.py` — scores the summarizer against the 3-article synthetic
corpus in `data/corpus.json` (articles + reference summaries written for
this project, clearly labelled synthetic) and writes `metrics.json`.

## How to run

```bash
pip install -r requirements.txt

# Summarize a file (3 sentences by default)
python summarizer.py --file data/example_article.txt --sentences 3

# Or pipe text in
cat my_article.txt | python summarizer.py --sentences 5

# Tune the relevance/diversity trade-off
python summarizer.py --file data/example_article.txt --lambda 0.5

# Reproduce the evaluation (writes metrics.json)
python evaluate.py

# Run the tests
python -m unittest test_summarizer -v
```

## Results (actually run, 3 Dec 2026)

- **Tests: 16/16 pass** (scikit-learn 1.9.1), including a test that MMR
  with low lambda really does pick a diverse sentence where pure relevance
  repeats near-duplicates, and a test that ROUGE-L penalises word order
  while ROUGE-1 does not.
- **Evaluation on the 3-article synthetic corpus** (3-sentence summaries,
  human-written reference summaries):

  | article | method | ROUGE-1 | ROUGE-L |
  | --- | --- | --- | --- |
  | solar-pumps | MMR | 0.5342 | 0.3425 |
  | solar-pumps | lead-3 | 0.5517 | 0.3724 |
  | tool-library | MMR | 0.4636 | 0.3974 |
  | tool-library | lead-3 | 0.3742 | 0.2968 |
  | campus-shuttles | MMR | 0.4568 | 0.3086 |
  | campus-shuttles | lead-3 | 0.5276 | 0.4417 |
  | **mean** | **MMR** | **0.4849** | **0.3495** |
  | **mean** | **lead-3** | **0.4845** | **0.3703** |

  The honest headline: **MMR ties lead-3 on ROUGE-1 (0.4849 vs 0.4845) and
  loses slightly on ROUGE-L (0.3495 vs 0.3703)**. MMR wins clearly on one
  article, loses on the other two. That is the classic summarization
  result — the lead baseline is famously hard to beat on news-style text,
  because journalists front-load the key facts. MMR's value shows up on
  documents where the important sentences are *not* at the top, and in
  avoiding repetition; this tiny corpus cannot prove either way.

## Example

Input (first article in `data/corpus.json`, synthetic): a 12-sentence story
about solar water pumps in a Rajasthan village. Output:

> - Farmers in the village of Kherwara in Rajasthan have begun replacing
>   diesel water pumps with solar-powered ones, and the change is already
>   visible in their fields.
> - A diesel pump costs a farmer about 4,000 rupees a month in fuel, while
>   a solar pump, once installed, costs almost nothing to run.
> - Yields have risen by about a fifth, according to the cooperative,
>   because farmers can water their crops on schedule instead of waiting
>   for fuel money.

## Limits

- **Extractive only** — it copies sentences, never rewrites; it cannot
  fuse two facts into one sentence the way an abstractive model can.
- **Tiny synthetic corpus** — 3 articles written for this project. The
  ROUGE numbers are a pipeline check, not a benchmark score; do not quote
  them as general summarization performance.
- **TF-IDF has no semantics** — sentences sharing no words score as
  unrelated even when they mean the same thing; embeddings would fix this.
- **Reference summaries are mine** — ROUGE measures overlap with one
  person's idea of a good summary, which is itself subjective.
- **Sentence splitting is regex-based** — unusual punctuation or
  abbreviations outside the small built-in list can split wrongly.

## 2-minute explainer

**Problem:** long documents need short versions, and the naive approach —
take the first three sentences — misses anything important buried later
and can repeat the same point. **Approach:** I turn every sentence into a
TF-IDF vector and score it by similarity to the document centroid, which
measures how representative it is; then I select greedily with Maximal
Marginal Relevance, a lambda-weighted mix of relevance and novelty, so each
new sentence must add information the summary does not already have. The
picked sentences are returned in document order so the summary still reads
naturally. I also implemented ROUGE-1 and ROUGE-L from scratch to evaluate
against human-written reference summaries. **Results:** 16/16 tests pass,
and on my 3-article synthetic corpus the MMR summary ties the strong
lead-3 baseline on ROUGE-1 (0.485 vs 0.485) — an honest tie, not a win —
which matches the known literature result that lead is hard to beat on
news-style text. **Limits:** extractive only, TF-IDF has no semantics, and
the corpus is three synthetic articles, so the numbers prove the pipeline
works, not that it generalises.
