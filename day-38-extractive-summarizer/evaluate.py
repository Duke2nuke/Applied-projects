"""Evaluate the summarizer on the synthetic corpus in data/corpus.json.

For each article, compare the TF-IDF + MMR summary against the human-written
reference summary with ROUGE-1 and ROUGE-L F1, and do the same for the
lead-3 baseline (first 3 sentences). Writes metrics.json next to this file
and prints a table. Every number reported is from this run, on synthetic
articles written for this project — not a real benchmark.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarizer import lead_baseline, rouge_1_f1, rouge_l_f1, summarize

HERE = Path(__file__).resolve().parent


def main() -> int:
    corpus = json.loads((HERE / "data" / "corpus.json").read_text(encoding="utf-8"))
    rows = []
    for article in corpus:
        for name, fn in (("mmr", summarize), ("lead3", lead_baseline)):
            summary = " ".join(fn(article["text"], 3))
            rows.append({
                "article": article["id"],
                "method": name,
                "rouge1_f1": round(rouge_1_f1(summary, article["reference"]), 4),
                "rougeL_f1": round(rouge_l_f1(summary, article["reference"]), 4),
                "summary": summary,
            })

    def mean(method: str, key: str) -> float:
        vals = [r[key] for r in rows if r["method"] == method]
        return round(sum(vals) / len(vals), 4)

    metrics = {
        "corpus": "data/corpus.json (3 synthetic articles, 3-sentence summaries)",
        "n_articles": len(corpus),
        "per_article": rows,
        "mean": {
            "mmr": {"rouge1_f1": mean("mmr", "rouge1_f1"), "rougeL_f1": mean("mmr", "rougeL_f1")},
            "lead3": {"rouge1_f1": mean("lead3", "rouge1_f1"), "rougeL_f1": mean("lead3", "rougeL_f1")},
        },
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"{'article':<16} {'method':<6} {'ROUGE-1':>8} {'ROUGE-L':>8}")
    for r in rows:
        print(f"{r['article']:<16} {r['method']:<6} {r['rouge1_f1']:>8.4f} {r['rougeL_f1']:>8.4f}")
    print(f"\nmean MMR   ROUGE-1 {metrics['mean']['mmr']['rouge1_f1']:.4f}  ROUGE-L {metrics['mean']['mmr']['rougeL_f1']:.4f}")
    print(f"mean lead3 ROUGE-1 {metrics['mean']['lead3']['rouge1_f1']:.4f}  ROUGE-L {metrics['mean']['lead3']['rougeL_f1']:.4f}")
    print("wrote metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
