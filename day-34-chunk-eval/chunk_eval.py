"""chunk-eval: RAG chunking-strategy evaluator (stdlib-only).

Given a small synthetic corpus with planted facts and questions whose
answers live in exactly one passage, this tool chunks the corpus three
ways (fixed-size windows, sentence-boundary chunks, overlapping
windows), retrieves with TF-IDF for each strategy, and reports
recall@1, recall@3, mean rank of the gold chunk and mean tokens per
chunk -- naming the winner and the margin.

The corpus is synthetic and fictional (a made-up town, invented
prices and timetables), so the scores are pipeline proof on a small
smoke-test set, not a benchmark claim about real corpora.

Lineage: the TF-IDF retriever idea comes from Day 10 (local RAG QA)
and the chunk-budget thinking from Day 13 (context budget packer);
those retrieve and pack, this one measures. The code here is written
fresh for this tool.

Usage:
    python chunk_eval.py            # text table on stdout
    python chunk_eval.py --json     # JSON report on stdout
    python chunk_eval.py --json results.json   # also write the file
    python chunk_eval.py --chunk-size 300 --top-k 5
"""

import argparse
import json
import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(HERE, "corpus.json")

DEFAULT_CHUNK_SIZE = 200
DEFAULT_TOP_K = 3

WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase alphanumeric tokens."""
    return WORD_RE.findall(text.lower())


def split_sentences(text):
    """Split a document into sentences on . ! ? followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------- chunking

def chunk_fixed(doc_id, text, size):
    """Fixed-size character windows, no overlap, sentences may split."""
    chunks = []
    for start in range(0, len(text), size):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append({"doc": doc_id, "text": piece})
    return chunks


def chunk_sentence(doc_id, text, size):
    """Group whole sentences into chunks of at most `size` chars.

    A sentence is never split; a single sentence longer than `size`
    becomes its own chunk.
    """
    chunks = []
    current = ""
    for sentence in split_sentences(text):
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append({"doc": doc_id, "text": current})
            current = sentence
        else:
            current = f"{current} {sentence}".strip() if current else sentence
    if current:
        chunks.append({"doc": doc_id, "text": current})
    return chunks


def chunk_overlap(doc_id, text, size):
    """Fixed-size windows with 50% overlap between neighbours."""
    chunks = []
    step = max(1, size // 2)
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append({"doc": doc_id, "text": piece})
        if start + size >= len(text):
            break
        start += step
    return chunks


CHUNKERS = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentence,
    "overlap": chunk_overlap,
}


# ---------------------------------------------------------------- TF-IDF

def build_index(chunks):
    """Return (doc_freq, idf, chunk_vectors) for cosine retrieval."""
    doc_freq = Counter()
    chunk_tokens = []
    for chunk in chunks:
        tokens = tokenize(chunk["text"])
        chunk_tokens.append(tokens)
        for token in set(tokens):
            doc_freq[token] += 1
    n = len(chunks)
    idf = {t: math.log((1 + n) / (1 + df)) + 1.0 for t, df in doc_freq.items()}
    vectors = []
    for tokens in chunk_tokens:
        counts = Counter(tokens)
        vectors.append({t: c * idf.get(t, 1.0) for t, c in counts.items()})
    return idf, vectors


def cosine(vec_a, vec_b):
    dot = sum(v * vec_b.get(t, 0.0) for t, v in vec_a.items())
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(query, chunks, idf, vectors, top_k):
    """Rank chunks by TF-IDF cosine similarity to the query."""
    query_vec = {}
    for token, count in Counter(tokenize(query)).items():
        query_vec[token] = count * idf.get(token, 1.0)
    scored = [(cosine(query_vec, vec), i) for i, vec in enumerate(vectors)]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [chunks[i] for _, i in scored[:top_k]], [s for s, _ in scored[:top_k]]


# ---------------------------------------------------------------- scoring

def normalise(text):
    """Lowercase and collapse whitespace, for exact-span matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def contains_gold(chunk_text, answer):
    """True if the chunk contains the whole answer span verbatim.

    This is the standard passage-retrieval rule: the answer must
    survive inside one retrieved chunk. A chunking strategy that
    cuts a window boundary through the middle of the answer span
    loses that question -- which is exactly the failure this tool
    measures.
    """
    return normalise(answer) in normalise(chunk_text)


def evaluate(strategy, corpus, chunk_size, top_k):
    """Run one chunking strategy over the whole question set."""
    chunker = CHUNKERS[strategy]
    chunks = []
    for doc in corpus["documents"]:
        chunks.extend(chunker(doc["id"], doc["text"], chunk_size))
    idf, vectors = build_index(chunks)

    per_question = []
    hits_at_1 = 0
    hits_at_3 = 0
    ranks = []
    for question in corpus["questions"]:
        ranked, _ = retrieve(question["question"], chunks, idf, vectors, top_k)
        rank = None
        for i, chunk in enumerate(ranked, start=1):
            if contains_gold(chunk["text"], question["answer"]):
                rank = i
                break
        per_question.append({
            "question": question["question"],
            "gold_doc": question["gold_doc"],
            "answer": question["answer"],
            "rank": rank,
            "top_chunk": ranked[0]["text"] if ranked else "",
            "top_doc": ranked[0]["doc"] if ranked else "",
        })
        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        if rank is not None:
            ranks.append(rank)

    n_questions = len(corpus["questions"])
    tokens_per_chunk = [len(tokenize(c["text"])) for c in chunks]
    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "top_k": top_k,
        "n_chunks": len(chunks),
        "recall_at_1": hits_at_1 / n_questions,
        "recall_at_3": hits_at_3 / n_questions,
        "mean_rank": (sum(ranks) / len(ranks)) if ranks else None,
        "mean_tokens_per_chunk": sum(tokens_per_chunk) / len(tokens_per_chunk),
        "per_question": per_question,
    }


def sort_key(result):
    """Best first: recall@1, then recall@3, then lowest mean rank,
    then fewest tokens per chunk."""
    mean_rank = result["mean_rank"] if result["mean_rank"] is not None else 99.0
    return (-result["recall_at_1"], -result["recall_at_3"], mean_rank,
            result["mean_tokens_per_chunk"])


def run_all(corpus, chunk_size=DEFAULT_CHUNK_SIZE, top_k=DEFAULT_TOP_K):
    results = {name: evaluate(name, corpus, chunk_size, top_k)
               for name in CHUNKERS}
    ordered = sorted(results.values(), key=sort_key)
    best = ordered[0]
    # A tie is when the top strategies agree on recall@1 and recall@3:
    # naming a winner then would be arbitrary.
    winners = [r["strategy"] for r in ordered
               if r["recall_at_1"] == best["recall_at_1"]
               and r["recall_at_3"] == best["recall_at_3"]]
    return results, winners


def load_corpus(path=CORPUS_PATH):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def format_table(results, winners):
    lines = []
    lines.append("chunk-eval: RAG chunking-strategy comparison")
    lines.append(f"chunk size {results['fixed']['chunk_size']} chars, "
                 f"top-{results['fixed']['top_k']}, "
                 f"{len(results['fixed']['per_question'])} synthetic questions")
    lines.append("")
    header = f"{'strategy':<10} {'chunks':>6} {'recall@1':>8} {'recall@3':>8} {'mean rank':>9} {'tok/chunk':>9}"
    lines.append(header)
    lines.append("-" * len(header))
    for name in ("fixed", "sentence", "overlap"):
        r = results[name]
        mean_rank = f"{r['mean_rank']:.2f}" if r["mean_rank"] is not None else "  --  "
        lines.append(f"{name:<10} {r['n_chunks']:>6} {r['recall_at_1']:>8.2f} "
                     f"{r['recall_at_3']:>8.2f} {mean_rank:>9} "
                     f"{r['mean_tokens_per_chunk']:>9.1f}")
    lines.append("")
    lines.append("rank of the gold chunk per question (1 = top hit, - = not in top-3):")
    q_header = f"{'#':>2} {'question (short)':<38} {'fixed':>6} {'sentence':>8} {'overlap':>7}"
    lines.append(q_header)
    lines.append("-" * len(q_header))
    questions = results["fixed"]["per_question"]
    for i, q in enumerate(questions, start=1):
        short = q["question"][:36]
        cells = []
        for name, width in (("fixed", 6), ("sentence", 8), ("overlap", 7)):
            rank = results[name]["per_question"][i - 1]["rank"]
            cells.append(f"{rank if rank is not None else '-':>{width}}")
        lines.append(f"{i:>2} {short:<38} " + " ".join(cells))
    lines.append("")
    if len(winners) == 1:
        winner = results[winners[0]]
        lines.append(f"Winner: {winners[0]} (recall@1 {winner['recall_at_1']:.2f}, "
                     f"recall@3 {winner['recall_at_3']:.2f})")
    else:
        best = results[winners[0]]
        lines.append(f"Tie: {' and '.join(winners)} "
                     f"(recall@1 {best['recall_at_1']:.2f}, "
                     f"recall@3 {best['recall_at_3']:.2f}) -- no strategy "
                     f"separates on this set")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate RAG chunking strategies on a synthetic corpus.")
    parser.add_argument("--json", nargs="?", const="-", metavar="FILE",
                        help="emit JSON report (to stdout, or to FILE)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--corpus", default=CORPUS_PATH)
    args = parser.parse_args(argv)

    corpus = load_corpus(args.corpus)
    results, winners = run_all(corpus, args.chunk_size, args.top_k)
    report = {"winners": winners, "strategies": results}

    if args.json is not None:
        payload = json.dumps(report, indent=2)
        if args.json == "-":
            print(payload)
        else:
            with open(args.json, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
            print(format_table(results, winners))
            print(f"\nJSON report written to {args.json}")
    else:
        print(format_table(results, winners))
    return 0


if __name__ == "__main__":
    sys.exit(main())
