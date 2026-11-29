# Day 34 — chunk-eval: RAG Chunking-Strategy Evaluator (Day A: trending-skill)

A stdlib-only CLI that **measures whether your RAG chunking actually
helps retrieval**, instead of assuming it does. It chunks a small
synthetic corpus three ways, retrieves with TF-IDF for each strategy,
and reports recall@1, recall@3, mean rank and mean tokens per chunk —
naming the winner and the margin.

## The trend behind it

- **AI evals** are named in **at least 37% of AI Engineer postings**
  (InterviewStack, updated 26 Nov 2026; Heavybit's smaller sample
  puts it at 61%), and **RAG in 45%** — evals travel together with
  observability in the postings data.
- The 29 Nov 2026 AI Engineer roadmap (Support Me Techs) lists
  *"chunking documents and choosing chunk size"* and *"measuring
  retrieval quality separately from answer quality"* as core RAG
  skills, and a Nov 2026 hiring-manager piece on Medium names
  *"evaluated four chunking strategies against a 50-question golden
  dataset in CI/CD"* as the difference between a RAG demo and a
  shortlist.
- Yesterday's trending summary (28 Nov) had the same picture: evals
  ≥37% of AI Engineer postings, RAG 26.7–45% but now assumed
  infrastructure — so the valuable skill is *measuring* the pipeline,
  not building another chatbot on top of it.

## What it does

1. Loads `corpus.json`: 12 short documents about a fictional town
   (Brindlewick — library, bus timetable, bakery, football ground…),
   each with a planted fact, plus 10 questions whose answers are one
   exact span in one passage. Every answer span appears in exactly
   one document (checked by a test), so a hit always credits the
   right passage.
2. Chunks the corpus three ways at 200 characters:
   - **fixed** — plain character windows, no overlap; sentences may split.
   - **sentence** — whole sentences grouped up to the size limit; a
     sentence is never split.
   - **overlap** — 200-char windows with 50% overlap between neighbours.
3. Retrieves top-3 chunks per question with a TF-IDF cosine retriever
   (the retriever idea comes from Day 10, local RAG QA; the code here
   is written fresh for this tool).
4. Scores each strategy: a question counts as retrieved at rank *r*
   if a chunk containing the **whole answer span verbatim** is the
   *r*-th result. A window boundary cutting through the answer span
   loses that question — that is the failure being measured.

## Measured results (run 29 Nov 2026, chunk size 200, top-3)

| strategy | chunks | recall@1 | recall@3 | mean rank | tok/chunk |
|----------|-------:|---------:|---------:|----------:|----------:|
| fixed    | 36 | 0.80 | 1.00 | 1.20 | 27.2 |
| sentence | 41 | 0.90 | 1.00 | 1.10 | 23.4 |
| overlap  | 49 | **1.00** | 1.00 | **1.00** | 33.3 |

**Winner: overlap** — recall@1 1.00 vs 0.90 (sentence) vs 0.80
(fixed). Overlap wins here because each answer span gets two windows
to survive intact; fixed loses exactly the questions where a window
boundary falls inside the answer span (Q2, Q5 rank 2). Sentence
chunking never splits a span but its chunks carry more surrounding
text, so one question ranks 2nd instead of 1st.

Rank of the gold chunk per question (1 = top hit, - = not in top-3):

| # | question | fixed | sentence | overlap |
|---|----------|------:|---------:|--------:|
| 1 | late fee per book per day, library | 1 | 1 | 1 |
| 2 | Route 7 bus times, Saturdays | 2 | 2 | 1 |
| 3 | sourdough loaf price, bakery | 1 | 1 | 1 |
| 4 | Wrenfield Ground capacity | 1 | 1 | 1 |
| 5 | museum guided-tour times | 2 | 1 | 1 |
| 6 | lane swimming hours, pool | 1 | 1 | 1 |
| 7 | allotment plot price per year | 1 | 1 | 1 |
| 8 | Gazette yearly subscription | 1 | 1 | 1 |
| 9 | stalls at Harrowgate Market | 1 | 1 | 1 |
| 10 | Wrenfield Cinema ticket price | 1 | 1 | 1 |

The same run at chunk size 150 flips the winner — sentence wins
(recall@1 0.80) while overlap drops to 0.60 and fixed to 0.70,
because smaller windows fragment the answer spans. Chunk size and
strategy interact; neither is "best" in general. Try it:
`python chunk_eval.py --chunk-size 150`.

## How to run

Requires Python 3.9+. No third-party packages.

```bash
python chunk_eval.py                 # text table on stdout
python chunk_eval.py --json          # JSON report on stdout
python chunk_eval.py --json results.json   # also write the report file
python chunk_eval.py --chunk-size 150 --top-k 5
```

Run the tests (18 tests, stdlib `unittest`):

```bash
python -m unittest test_chunk_eval -v
# Ran 18 tests in ~0.2s — OK
```

Bring your own corpus: a JSON file with `documents` (`id`, `text`)
and `questions` (`question`, `gold_doc`, `gold_sentence`,
`answer` — the exact answer span, which must appear verbatim in the
gold document). Then `python chunk_eval.py --corpus my_corpus.json`.

## 2-minute explainer

**Problem.** Most RAG projects pick a chunk size by feel — 500
characters, or "whatever the tutorial used" — and never check whether
retrieval actually finds the answer. Chunking is the cheapest thing to
change in a RAG pipeline and the least measured.

**Approach.** Build a tiny golden set where you *know* the answer and
exactly where it lives, then ablate the chunking strategy while
holding everything else fixed: same corpus, same retriever, same
top-k. Score with recall@1/recall@3 on the verbatim answer span, so a
strategy only scores when the whole answer survives inside one
retrieved chunk.

**Results.** On this 10-question synthetic set at 200 chars, overlap
retrieves every answer at rank 1, sentence-boundary 9/10, fixed
windows 8/10 — and at 150 chars the ranking flips, with sentence
winning and overlap last. The lesson is the interaction, not the
trophy: measure chunk size *and* strategy together on your own data.

**Limits.** 10 questions is a smoke-test eval, not a benchmark — one
flipped question swings recall@1 by 10 points. The corpus is
synthetic and fictional (invented town, prices and times), TF-IDF
retrieval favours keyword overlap so it rewards strategies that keep
keywords together, and there are no embeddings, no reranking and no
real documents. Use this to learn the *method* (golden set + ablation
+ recall), then rebuild the corpus from your own documents before
trusting any number it prints.

## Files

- `chunk_eval.py` — chunkers, TF-IDF retriever, scorer, CLI
- `corpus.json` — the synthetic 12-document corpus + 8 questions
- `results.json` — the JSON report from the 29 Nov 2026 run
- `test_chunk_eval.py` — 18 tests (including the answer-span
  uniqueness invariant)
- `requirements.txt` — empty (stdlib only)
