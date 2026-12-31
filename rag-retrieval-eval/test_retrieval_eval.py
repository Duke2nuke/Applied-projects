import unittest

from retrieval_eval import (
    BM25,
    evaluate,
    load_corpus,
    load_queries,
    recall_at_k,
    reciprocal_rank,
    reciprocal_rank_fusion,
    sentence_chunks,
    tokenize,
)


class TestRetrievalEval(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Data-Leakage, v2!"), ["data", "leakage", "v2"])

    def test_corpus_and_queries_are_consistent(self):
        corpus, queries = load_corpus(), load_queries()
        ids = {d["id"] for d in corpus}
        self.assertEqual(len(ids), len(corpus))
        for query in queries:
            self.assertTrue(set(query["relevant"]) <= ids, query)

    def test_bm25_ranks_matching_doc_first(self):
        bm25 = BM25(["cats sleep all day", "dogs bark at night", "cats and dogs"])
        scores = bm25.scores("cats sleep")
        self.assertEqual(int(scores.argmax()), 0)

    def test_sentence_chunks_respect_word_limit(self):
        text = "One two three. Four five six seven. Eight nine."
        chunks = sentence_chunks(text, max_words=4)
        self.assertTrue(all(len(c.split()) <= 7 for c in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())

    def test_metrics_known_values(self):
        ranked = ["a", "b", "c", "d"]
        self.assertEqual(recall_at_k(ranked, ["b", "d"], 2), 0.5)
        self.assertEqual(recall_at_k(ranked, ["b", "d"], 4), 1.0)
        self.assertEqual(reciprocal_rank(ranked, ["c"]), 1 / 3)
        self.assertEqual(reciprocal_rank(ranked, ["z"]), 0.0)

    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
        self.assertEqual(set(fused[:2]), {"a", "b"})

    def test_full_evaluation(self):
        report = evaluate(load_corpus(), load_queries())
        self.assertEqual(len(report["results"]), 6)
        for result in report["results"].values():
            for key in ("recall@1", "recall@3", "recall@5", "mrr"):
                self.assertTrue(0.0 <= result[key] <= 1.0, key)
            self.assertLessEqual(result["recall@1"], result["recall@3"])
            self.assertLessEqual(result["recall@3"], result["recall@5"])


if __name__ == "__main__":
    unittest.main()
