"""Tests for chunk_eval. Run with: python -m unittest test_chunk_eval -v"""

import json
import os
import subprocess
import sys
import unittest

import chunk_eval
from chunk_eval import (
    build_index,
    chunk_fixed,
    chunk_overlap,
    chunk_sentence,
    contains_gold,
    cosine,
    evaluate,
    load_corpus,
    retrieve,
    run_all,
    split_sentences,
    tokenize,
)

DIR = os.path.dirname(os.path.abspath(__file__))


class TestChunkers(unittest.TestCase):
    def test_fixed_never_exceeds_size(self):
        text = "word " * 100
        for chunk in chunk_fixed("d", text.strip(), 50):
            self.assertLessEqual(len(chunk["text"]), 50)

    def test_fixed_covers_whole_text(self):
        text = "abcdefghijklmnopqrstuvwxyz" * 10
        joined = "".join(c["text"] for c in chunk_fixed("d", text, 40))
        self.assertEqual(joined, text)

    def test_fixed_keeps_doc_id(self):
        chunks = chunk_fixed("library", "hello world", 5)
        self.assertTrue(all(c["doc"] == "library" for c in chunks))

    def test_sentence_never_splits_a_sentence(self):
        text = ("First sentence here. Second sentence is a bit longer. "
                "Third one.")
        sentences = split_sentences(text)
        for chunk in chunk_sentence("d", text, 30):
            for sentence in split_sentences(chunk["text"]):
                self.assertIn(sentence, sentences)

    def test_sentence_chunks_fit_size_unless_one_sentence_is_long(self):
        text = "Short one. Another short one. A third short one here."
        for chunk in chunk_sentence("d", text, 25):
            self.assertTrue(len(chunk["text"]) <= 25
                            or len(split_sentences(chunk["text"])) == 1)

    def test_overlap_shares_text_between_neighbours(self):
        text = "a" * 100
        chunks = chunk_overlap("d", text, 40)
        self.assertGreater(len(chunks), len(chunk_fixed("d", text, 40)))
        # 50% overlap: chunk 1 starts where chunk 0 is half done
        self.assertEqual(chunks[1]["text"], text[20:60])
        self.assertEqual(chunks[0]["text"], text[0:40])


class TestRetrieval(unittest.TestCase):
    def test_tokenize_lowercases_and_strips_punctuation(self):
        self.assertEqual(tokenize("Hello, World! 07:40."),
                         ["hello", "world", "07", "40"])

    def test_cosine_identical_is_one(self):
        vec = {"a": 2.0, "b": 1.0}
        self.assertAlmostEqual(cosine(vec, vec), 1.0)

    def test_cosine_disjoint_is_zero(self):
        self.assertEqual(cosine({"a": 1.0}, {"b": 1.0}), 0.0)

    def test_retrieve_ranks_exact_match_first(self):
        chunks = [{"doc": "x", "text": "sourdough costs three pounds"},
                  {"doc": "y", "text": "bus leaves at seven forty"}]
        idf, vectors = build_index(chunks)
        ranked, _ = retrieve("sourdough three pounds", chunks, idf, vectors, 2)
        self.assertEqual(ranked[0]["doc"], "x")

    def test_contains_gold_needs_whole_span(self):
        self.assertTrue(contains_gold("fee of forty pence per book per day",
                                      "forty pence per book per day"))
        # A window boundary cutting the span in half loses the answer.
        self.assertFalse(contains_gold("fee of forty pence per book",
                                       "forty pence per book per day"))
        self.assertFalse(contains_gold("per day after the due date",
                                       "forty pence per book per day"))


class TestEvaluate(unittest.TestCase):
    def test_evaluate_metrics_in_range(self):
        corpus = load_corpus()
        result = evaluate("sentence", corpus, 200, 3)
        self.assertEqual(result["n_chunks"], 41)
        self.assertTrue(0.0 <= result["recall_at_1"] <= 1.0)
        self.assertTrue(0.0 <= result["recall_at_3"] <= 1.0)
        self.assertEqual(len(result["per_question"]), 10)

    def test_measured_ordering_at_size_200(self):
        # Real numbers from the 29 Nov run on this corpus: overlap
        # wins because each answer span gets two windows to survive
        # intact; fixed loses when a boundary cuts through a span.
        corpus = load_corpus()
        results, winners = run_all(corpus, 200, 3)
        self.assertEqual(results["overlap"]["recall_at_1"], 1.0)   # 10/10
        self.assertEqual(results["sentence"]["recall_at_1"], 0.9)   # 9/10
        self.assertEqual(results["fixed"]["recall_at_1"], 0.8)     # 8/10
        self.assertEqual(winners, ["overlap"])

    def test_recall_at_3_is_perfect_on_this_corpus(self):
        corpus = load_corpus()
        results, _ = run_all(corpus, 200, 3)
        for name in ("fixed", "sentence", "overlap"):
            self.assertEqual(results[name]["recall_at_3"], 1.00)


class TestCorpus(unittest.TestCase):
    def test_every_answer_is_verbatim_in_its_gold_doc(self):
        corpus = load_corpus()
        self.assertEqual(len(corpus["documents"]), 12)
        self.assertEqual(len(corpus["questions"]), 10)
        docs = {d["id"]: d["text"] for d in corpus["documents"]}
        for question in corpus["questions"]:
            self.assertIn(question["answer"], docs[question["gold_doc"]])
            gold = split_sentences(docs[question["gold_doc"]])
            self.assertLess(question["gold_sentence"], len(gold))

    def test_every_answer_span_is_unique_to_one_document(self):
        # The eval scores a chunk as a hit when it contains the answer
        # span, so a span appearing in two documents would credit the
        # wrong document. Guard the invariant.
        corpus = load_corpus()
        docs = {d["id"]: d["text"] for d in corpus["documents"]}
        for question in corpus["questions"]:
            holders = [doc_id for doc_id, text in docs.items()
                       if question["answer"] in text]
            self.assertEqual(holders, [question["gold_doc"]],
                             question["answer"])


class TestCLI(unittest.TestCase):
    def test_cli_exits_zero_and_names_a_winner(self):
        proc = subprocess.run([sys.executable, "chunk_eval.py"],
                              cwd=DIR, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Winner: overlap", proc.stdout)

    def test_cli_json_flag_writes_valid_report(self):
        out = os.path.join(DIR, "test_report.json")
        try:
            proc = subprocess.run(
                [sys.executable, "chunk_eval.py", "--json", out],
                cwd=DIR, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0)
            with open(out, encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["winners"], ["overlap"])
            self.assertEqual(set(report["strategies"]),
                             {"fixed", "sentence", "overlap"})
        finally:
            if os.path.exists(out):
                os.remove(out)


if __name__ == "__main__":
    unittest.main()
