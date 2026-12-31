"""RAG retrieval evaluation: TF-IDF vs BM25 vs hybrid, doc vs chunk.

Earlier projects in this repo built RAG pipelines (Day 10 local RAG,
Day 16 LangGraph agent, Day 34 chunking). This one does not answer
questions at all. It measures the retrieval layer on its own, which
is where most RAG failures actually start: if the right document is
not in the top-k, no generator can save the answer.

Four configurations are compared fairly on the same corpus and the
same golden query set:
  tfidf-doc     TF-IDF cosine over whole documents
  bm25-doc      BM25 (implemented from scratch) over whole documents
  hybrid-doc    reciprocal-rank fusion of the two rankings above
  tfidf-chunk   TF-IDF over sentence chunks, mapped back to documents
  bm25-chunk    BM25 over sentence chunks, mapped back to documents
  lsa-doc       TF-IDF + truncated SVD latent-semantic retrieval

Metrics: recall@1/3/5 and MRR against known relevant documents,
plus per-query latency and a failure list naming the queries the
best configuration still ranks poorly. No LLM calls, no API keys.

Usage:
    python3 retrieval_eval.py            # writes report.json + report.md
    python3 retrieval_eval.py --query "how do I stop data leakage"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).parent
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_corpus(path: Path = HERE / "corpus.json") -> list[dict]:
    return json.loads(path.read_text())["documents"]


def load_queries(path: Path = HERE / "queries.json") -> list[dict]:
    return json.loads(path.read_text())["queries"]


def sentence_chunks(text: str, max_words: int = 35) -> list[str]:
    """Group whole sentences into chunks of at most max_words words."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], []
    for sentence in sentences:
        words = sentence.split()
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


class BM25:
    """Okapi BM25 from scratch: term frequency saturation + length norm."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokenised = [tokenize(d) for d in docs]
        self.doc_len = np.array([len(d) for d in self.tokenised], dtype=float)
        self.avg_len = self.doc_len.mean() if len(self.doc_len) else 0.0
        df: Counter = Counter()
        for doc in self.tokenised:
            df.update(set(doc))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.tokenised]

    def scores(self, query: str) -> np.ndarray:
        terms = tokenize(query)
        out = np.zeros(len(self.tokenised))
        for i, tf in enumerate(self.tf):
            norm = 1 - self.b + self.b * (self.doc_len[i] / self.avg_len if self.avg_len else 1.0)
            for term in terms:
                if term in tf:
                    f = tf[term]
                    out[i] += self.idf.get(term, 0.0) * f * (self.k1 + 1) / (f + self.k1 * norm)
        return out


class TfidfRetriever:
    def __init__(self, docs: list[str]):
        self.vectorizer = TfidfVectorizer(lowercase=True)
        self.matrix = self.vectorizer.fit_transform(docs)

    def scores(self, query: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]


class LsaRetriever:
    """TF-IDF + truncated SVD: a small latent-semantic retriever.

    No embedding model or download; SVD over the TF-IDF matrix lets
    documents match queries through co-occurring terms, which is the
    cheapest step beyond pure lexical matching.
    """

    def __init__(self, docs: list[str], n_components: int = 16):
        self.vectorizer = TfidfVectorizer(lowercase=True)
        matrix = self.vectorizer.fit_transform(docs)
        components = min(n_components, min(matrix.shape) - 1)
        self.svd = TruncatedSVD(n_components=components, random_state=42)
        self.doc_vectors = normalize(self.svd.fit_transform(matrix))

    def scores(self, query: str) -> np.ndarray:
        query_vector = normalize(self.svd.transform(self.vectorizer.transform([query])))
        return (self.doc_vectors @ query_vector.T).ravel()


def rank_from_scores(scores: np.ndarray, ids: list[str]) -> list[str]:
    """Rank ids by score, deduplicating (chunks map back to documents)."""
    order = np.argsort(-scores, kind="stable")
    seen, ranked = set(), []
    for i in order:
        if ids[i] not in seen:
            seen.add(ids[i])
            ranked.append(ids[i])
    return ranked


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda d: -fused[d])


def build_configs(corpus: list[dict]) -> dict:
    doc_ids = [d["id"] for d in corpus]
    doc_texts = [f"{d['title']}. {d['text']}" for d in corpus]
    chunk_ids, chunk_texts = [], []
    for d in corpus:
        for chunk in sentence_chunks(d["text"]):
            chunk_ids.append(d["id"])
            chunk_texts.append(f"{d['title']}. {chunk}")
    tfidf_doc, bm25_doc = TfidfRetriever(doc_texts), BM25(doc_texts)
    tfidf_chunk, bm25_chunk = TfidfRetriever(chunk_texts), BM25(chunk_texts)
    lsa_doc = LsaRetriever(doc_texts)
    return {
        "tfidf-doc": lambda q: rank_from_scores(tfidf_doc.scores(q), doc_ids),
        "bm25-doc": lambda q: rank_from_scores(bm25_doc.scores(q), doc_ids),
        "hybrid-doc": lambda q: reciprocal_rank_fusion([
            rank_from_scores(tfidf_doc.scores(q), doc_ids),
            rank_from_scores(bm25_doc.scores(q), doc_ids),
        ]),
        "tfidf-chunk": lambda q: rank_from_scores(
            tfidf_chunk.scores(q), chunk_ids),
        "bm25-chunk": lambda q: rank_from_scores(bm25_chunk.scores(q), chunk_ids),
        "lsa-doc": lambda q: rank_from_scores(lsa_doc.scores(q), doc_ids),
    }


def recall_at_k(ranked: list[str], relevant: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: list[str]) -> float:
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(corpus: list[dict], queries: list[dict]) -> dict:
    configs = build_configs(corpus)
    results, per_query = {}, {}
    for name, retrieve in configs.items():
        recalls = {1: [], 3: [], 5: []}
        rrs, latencies = [], []
        per_query[name] = {}
        retrieve(queries[0]["query"])  # warm-up, excluded from latency
        for query in queries:
            start = time.perf_counter()
            ranked = retrieve(query["query"])
            latencies.append((time.perf_counter() - start) * 1000.0)
            for k in recalls:
                recalls[k].append(recall_at_k(ranked, query["relevant"], k))
            rrs.append(reciprocal_rank(ranked, query["relevant"]))
            per_query[name][query["query"]] = ranked
        results[name] = {
            "recall@1": round(float(np.mean(recalls[1])), 4),
            "recall@3": round(float(np.mean(recalls[3])), 4),
            "recall@5": round(float(np.mean(recalls[5])), 4),
            "mrr": round(float(np.mean(rrs)), 4),
            "latency_ms_per_query_mean": round(float(np.mean(latencies)), 3),
        }
    best = max(results, key=lambda n: (results[n]["mrr"], results[n]["recall@3"]))
    failures = []
    for query in queries:
        ranked = per_query[best][query["query"]]
        first_relevant_rank = next(
            (i for i, d in enumerate(ranked, start=1) if d in query["relevant"]), None)
        if first_relevant_rank is None or first_relevant_rank > 3:
            failures.append({
                "query": query["query"],
                "relevant": query["relevant"],
                "first_relevant_rank": first_relevant_rank,
                "top3": ranked[:3],
            })
    return {
        "corpus_size": len(corpus),
        "query_count": len(queries),
        "results": results,
        "best_config_by_mrr": best,
        "failures_best_config": failures,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# RAG Retrieval Evaluation Report", "",
        f"Corpus: {report['corpus_size']} documents | Golden queries: {report['query_count']}",
        "",
        "| Config | Recall@1 | Recall@3 | Recall@5 | MRR | ms/query |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in report["results"].items():
        lines.append(
            f"| {name} | {r['recall@1']:.4f} | {r['recall@3']:.4f} | {r['recall@5']:.4f} "
            f"| {r['mrr']:.4f} | {r['latency_ms_per_query_mean']:.3f} |")
    lines += ["", f"Best by MRR: **{report['best_config_by_mrr']}**", "",
              "## Failures (best config, first relevant rank > 3)", ""]
    if report["failures_best_config"]:
        for f in report["failures_best_config"]:
            lines.append(
                f"- \"{f['query']}\" relevant={f['relevant']} "
                f"first_relevant_rank={f['first_relevant_rank']} top3={f['top3']}")
    else:
        lines.append("- None on this query set.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="run one query against every config and exit")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    corpus, queries = load_corpus(), load_queries()
    if args.query:
        for name, retrieve in build_configs(corpus).items():
            print(f"{name}: {retrieve(args.query)[:5]}")
        return
    report = evaluate(corpus, queries)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    md = render_markdown(report)
    (args.out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
