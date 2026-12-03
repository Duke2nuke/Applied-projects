"""Extractive text summarizer: TF-IDF sentence scoring + MMR diversity.

Given a document, the summarizer:
  1. splits it into sentences,
  2. scores each sentence by TF-IDF cosine similarity to the document
     centroid (how "central" the sentence is to the whole text),
  3. picks sentences greedily with Maximal Marginal Relevance (MMR):
     relevance to the document minus redundancy with sentences already
     picked, so the summary does not repeat the same point three times,
  4. returns the picked sentences in their original document order.

ROUGE-1 and ROUGE-L (implemented from scratch in this file) are provided
for evaluation against reference summaries.

Only scikit-learn is needed, for the TF-IDF vectorizer.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

_ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "vs.", "e.g.", "i.e.")
_PLACEHOLDER = "\u0001"


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping common abbreviations intact."""
    cleaned = " ".join(text.split())
    for abbr in _ABBREVIATIONS:
        cleaned = cleaned.replace(abbr, abbr[:-1] + _PLACEHOLDER)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
    sentences = [p.replace(_PLACEHOLDER, ".").strip() for p in parts]
    return [s for s in sentences if s]


# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------

def summarize(text: str, n_sentences: int = 3, lambda_mmr: float = 0.7) -> list[str]:
    """Return the `n_sentences` most representative sentences, in doc order.

    Relevance of a sentence = cosine similarity of its TF-IDF vector to the
    document centroid (the mean of all sentence vectors). Selection is MMR
    greedy: at each step pick the sentence maximising
    lambda * relevance - (1 - lambda) * max similarity to already-picked
    sentences. lambda=1.0 ignores redundancy; lambda=0.0 only avoids repeats.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    if len(sentences) <= n_sentences:
        return sentences

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(sentences)
    if matrix.shape[1] == 0:  # every sentence was stop words only
        return sentences[:n_sentences]

    centroid = np.asarray(matrix.mean(axis=0)).ravel()
    centroid = centroid / (np.linalg.norm(centroid) or 1.0)
    relevance = cosine_similarity(matrix, centroid.reshape(1, -1)).ravel()
    sim = cosine_similarity(matrix)

    selected: list[int] = []
    remaining = set(range(len(sentences)))
    while remaining and len(selected) < n_sentences:
        best_idx, best_score = None, -np.inf
        for i in remaining:
            redundancy = max((sim[i][j] for j in selected), default=0.0)
            score = lambda_mmr * relevance[i] - (1 - lambda_mmr) * redundancy
            if score > best_score:
                best_idx, best_score = i, score
        selected.append(best_idx)
        remaining.remove(best_idx)
    return [sentences[i] for i in sorted(selected)]


def lead_baseline(text: str, n_sentences: int = 3) -> list[str]:
    """The classic strong baseline: just take the first `n_sentences`."""
    return split_sentences(text)[:n_sentences]


# ---------------------------------------------------------------------------
# ROUGE (from scratch, unigram + LCS)
# ---------------------------------------------------------------------------

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_1_f1(candidate: str, reference: str) -> float:
    """ROUGE-1 F1 over lower-cased word unigrams (multiset overlap)."""
    cand, ref = _tokens(candidate), _tokens(reference)
    if not cand or not ref:
        return 0.0
    from collections import Counter

    overlap = sum((Counter(cand) & Counter(ref)).values())
    precision = overlap / len(cand)
    recall = overlap / len(ref)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _lcs_length(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l_f1(candidate: str, reference: str) -> float:
    """ROUGE-L F1 from the longest common subsequence of tokens."""
    cand, ref = _tokens(candidate), _tokens(reference)
    if not cand or not ref:
        return 0.0
    lcs = _lcs_length(cand, ref)
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extractive summarizer (TF-IDF + MMR).")
    parser.add_argument("--file", help="Text file to summarize (default: read stdin).")
    parser.add_argument("--sentences", type=int, default=3, help="Summary length in sentences.")
    parser.add_argument("--lambda", dest="lambda_mmr", type=float, default=0.7,
                        help="MMR trade-off: 1.0 = relevance only, 0.0 = diversity only.")
    parser.add_argument("--json", action="store_true", help="Print the summary as JSON.")
    args = parser.parse_args(argv)

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    if not text.strip():
        print("error: no input text", file=sys.stderr)
        return 2
    if not 0.0 <= args.lambda_mmr <= 1.0:
        print("error: --lambda must be between 0 and 1", file=sys.stderr)
        return 2

    summary = summarize(text, args.sentences, args.lambda_mmr)
    if args.json:
        print(json.dumps({"summary": summary}, indent=2))
    else:
        for sentence in summary:
            print(f"- {sentence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
