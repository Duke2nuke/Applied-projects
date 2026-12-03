"""Tests for the extractive summarizer (TF-IDF + MMR) and its ROUGE metrics."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarizer import (  # noqa: E402
    lead_baseline,
    rouge_1_f1,
    rouge_l_f1,
    split_sentences,
    summarize,
)

HERE = Path(__file__).resolve().parent

DOC = (
    "Cats sleep for most of the day and wake up hungry at dawn. "
    "A cat's diet should be mostly protein, with very little grain. "
    "Vets recommend fresh water available at all times for cats. "
    "Dogs need regular walks and a different diet from cats. "
    "Cats groom themselves for hours, which keeps their coats clean. "
    "A healthy cat visits the vet once a year for a checkup."
)


class TestSentenceSplitting(unittest.TestCase):
    def test_splits_on_periods(self):
        self.assertEqual(len(split_sentences(DOC)), 6)

    def test_abbreviation_not_split(self):
        self.assertEqual(len(split_sentences("Dr. Rao studies cats. She feeds them daily.")), 2)

    def test_empty_text(self):
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences("   "), [])


class TestSummarize(unittest.TestCase):
    def test_returns_requested_count(self):
        self.assertEqual(len(summarize(DOC, 3)), 3)

    def test_short_doc_returned_whole(self):
        self.assertEqual(summarize("One sentence only.", 3), ["One sentence only."])

    def test_empty_doc(self):
        self.assertEqual(summarize("", 3), [])

    def test_sentences_come_from_document(self):
        doc_sentences = set(split_sentences(DOC))
        for s in summarize(DOC, 3):
            self.assertIn(s, doc_sentences)

    def test_summary_in_document_order(self):
        doc_sentences = split_sentences(DOC)
        summary = summarize(DOC, 3)
        positions = [doc_sentences.index(s) for s in summary]
        self.assertEqual(positions, sorted(positions))

    def test_mmr_diversity_beats_pure_relevance(self):
        # Three near-identical sentences about cats + one about dogs:
        # pure relevance (lambda=1) should pick the repeated cat sentences,
        # MMR (lambda=0.5) should let the dog sentence in.
        doc = (
            "Cats sleep for most of the day in warm places. "
            "Cats sleep for most of the day on soft beds. "
            "Cats sleep for most of the day after eating. "
            "Dogs need long walks twice a day for exercise."
        )
        pure = summarize(doc, 2, lambda_mmr=1.0)
        diverse = summarize(doc, 2, lambda_mmr=0.0)
        self.assertNotIn("Dogs need long walks twice a day for exercise.", pure)
        self.assertIn("Dogs need long walks twice a day for exercise.", diverse)

    def test_deterministic(self):
        self.assertEqual(summarize(DOC, 3), summarize(DOC, 3))


class TestRouge(unittest.TestCase):
    def test_identical_text_scores_one(self):
        self.assertAlmostEqual(rouge_1_f1("the cat sat", "the cat sat"), 1.0)
        self.assertAlmostEqual(rouge_l_f1("the cat sat", "the cat sat"), 1.0)

    def test_disjoint_text_scores_zero(self):
        self.assertEqual(rouge_1_f1("cats sleep", "dogs bark loudly"), 0.0)
        self.assertEqual(rouge_l_f1("cats sleep", "dogs bark loudly"), 0.0)

    def test_partial_overlap_between_zero_and_one(self):
        score = rouge_1_f1("the cat sat on the mat", "the cat sat")
        self.assertTrue(0.0 < score < 1.0)

    def test_rouge_l_uses_word_order(self):
        # Same words, different order: ROUGE-1 is identical, ROUGE-L drops.
        forward = rouge_l_f1("the cat sat on the mat", "the cat sat on the mat")
        reversed_ = rouge_l_f1("mat the on sat cat the", "the cat sat on the mat")
        self.assertGreater(forward, reversed_)
        self.assertAlmostEqual(
            rouge_1_f1("mat the on sat cat the", "the cat sat on the mat"),
            rouge_1_f1("the cat sat on the mat", "the cat sat on the mat"),
        )

    def test_empty_candidate(self):
        self.assertEqual(rouge_1_f1("", "some reference"), 0.0)
        self.assertEqual(rouge_l_f1("", "some reference"), 0.0)


class TestCorpusEval(unittest.TestCase):
    def test_corpus_summaries_beat_or_match_lead_baseline(self):
        # Sanity check on the real corpus: MMR should not be worse than the
        # lead-3 baseline on mean ROUGE-1 (if it were, the method is broken).
        corpus = json.loads((HERE / "data" / "corpus.json").read_text(encoding="utf-8"))
        mmr_scores, lead_scores = [], []
        for article in corpus:
            ref = article["reference"]
            mmr_scores.append(rouge_1_f1(" ".join(summarize(article["text"], 3)), ref))
            lead_scores.append(rouge_1_f1(" ".join(lead_baseline(article["text"], 3)), ref))
        self.assertGreaterEqual(sum(mmr_scores) / len(mmr_scores),
                                sum(lead_scores) / len(lead_scores))


if __name__ == "__main__":
    unittest.main()
