"""Tests for fairness_audit. Run with: python -m unittest test_fairness_audit -v"""

import json
import os
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fairness_audit as fa


class TestLogisticRegression(unittest.TestCase):
    def test_sigmoid_extremes(self):
        self.assertAlmostEqual(fa.sigmoid(np.array([0.0]))[0], 0.5)
        self.assertGreater(fa.sigmoid(np.array([10.0]))[0], 0.999)
        self.assertLess(fa.sigmoid(np.array([-10.0]))[0], 0.001)

    def test_learns_linearly_separable_toy(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (400, 2))
        margin = np.abs(X[:, 0] + X[:, 1])
        X, y = X[margin > 0.5], (X[margin > 0.5, 0] + X[margin > 0.5, 1] > 0).astype(int)
        model = fa.LogisticRegression(lr=1.0, epochs=2000).fit(X, y)
        self.assertEqual(model.predict(X).tolist(), y.tolist())

    def test_probabilities_in_range(self):
        X, y_true, y_hist, _ = fa.generate_data(n=200, seed=1)
        model = fa.LogisticRegression(epochs=50).fit(X, y_hist)
        p = model.predict_proba(X)
        self.assertTrue(((p >= 0) & (p <= 1)).all())


class TestMetrics(unittest.TestCase):
    def test_audit_on_hand_computed_case(self):
        # Group 0: 4 people, 1 selected, 1 of 2 positives caught.
        # Group 1: 4 people, 3 selected, 2 of 2 positives caught.
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 0])
        group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        m = fa.audit(y_true, y_pred, group)
        self.assertAlmostEqual(m["selection_rate_group0"], 0.25)
        self.assertAlmostEqual(m["selection_rate_group1"], 0.75)
        self.assertAlmostEqual(m["demographic_parity_difference"], 0.50)
        self.assertAlmostEqual(m["disparate_impact_ratio"], 1 / 3)
        self.assertAlmostEqual(m["equal_opportunity_difference"], 0.50)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertEqual(m["verdict"], "FAIL")

    def test_verdict_passes_on_parity(self):
        m = {"disparate_impact_ratio": 0.95,
             "demographic_parity_difference": 0.03,
             "equal_opportunity_difference": -0.02}
        self.assertEqual(fa.verdict(m), "PASS")

    def test_verdict_fails_on_four_fifths_rule(self):
        m = {"disparate_impact_ratio": 0.79,
             "demographic_parity_difference": 0.05,
             "equal_opportunity_difference": 0.02}
        self.assertEqual(fa.verdict(m), "FAIL")


class TestData(unittest.TestCase):
    def test_deterministic_with_seed(self):
        X1, yt1, yh1, g1 = fa.generate_data(n=500, seed=7)
        X2, yt2, yh2, g2 = fa.generate_data(n=500, seed=7)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(yt1, yt2)
        np.testing.assert_array_equal(yh1, yh2)
        np.testing.assert_array_equal(g1, g2)

    def test_groups_balanced_and_proxy_correlated_with_group(self):
        X, _, _, group = fa.generate_data(n=4000, seed=42)
        self.assertAlmostEqual(group.mean(), 0.5, delta=0.03)
        proxy = X[:, fa.PROXY_INDEX]
        gap = proxy[group == 1].mean() - proxy[group == 0].mean()
        self.assertGreater(gap, 0.2, "proxy must differ by group")

    def test_labels_track_skill_not_group(self):
        X, y_true, y_hist, group = fa.generate_data(n=4000, seed=42)
        skill = X[:, 0]
        self.assertGreater(np.corrcoef(skill, y_true)[0, 1], 0.15)
        # True qualification rate is near-identical across groups:
        # group plays no part in the true label.
        self.assertAlmostEqual(y_true[group == 0].mean(),
                               y_true[group == 1].mean(), delta=0.05)
        # But the historical labels are biased: group 0's positive rate
        # in training labels is clearly lower.
        self.assertLess(y_hist[group == 0].mean(),
                        y_hist[group == 1].mean() - 0.05)


class TestAuditEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = fa.run_all(n=4000, seed=42)

    def test_biased_model_fails_four_fifths_rule(self):
        self.assertLess(self.res["biased"]["disparate_impact_ratio"], 0.80)
        self.assertEqual(self.res["biased"]["verdict"], "FAIL")

    def test_dropping_proxy_narrows_the_gap(self):
        self.assertLess(
            abs(self.res["fair"]["demographic_parity_difference"]),
            abs(self.res["biased"]["demographic_parity_difference"]))
        self.assertGreater(
            self.res["fair"]["disparate_impact_ratio"],
            self.res["biased"]["disparate_impact_ratio"])

    def test_threshold_adjustment_equalises_selection_rates(self):
        # Thresholds are fitted on TRAIN data, so equalisation is exact
        # there (up to one applicant per group); on held-out data only
        # sampling noise remains. Test the mechanism on train data.
        X, y_true, y_hist, group = fa.generate_data(n=4000, seed=42)
        (Xtr, _, ytr_hist, gtr, _, _, _, _) = fa.train_test_split(
            X, y_true, y_hist, group, seed=42)
        fair = fa.LogisticRegression().fit(Xtr[:, :fa.PROXY_INDEX],
                                           ytr_hist)
        target = float(fair.predict(Xtr[:, :fa.PROXY_INDEX]).mean())
        thresholds = fa.adjusted_thresholds(
            fair, Xtr[:, :fa.PROXY_INDEX], gtr, target)
        pred = fa.predict_with_thresholds(
            fair, Xtr[:, :fa.PROXY_INDEX], gtr, thresholds)
        m = fa.audit(ytr_hist, pred, gtr)
        self.assertAlmostEqual(m["selection_rate_group0"],
                               m["selection_rate_group1"], delta=0.01)

    def test_threshold_adjustment_does_not_worsen_test_parity(self):
        m = self.res["threshold_adjusted"]
        self.assertGreaterEqual(
            m["disparate_impact_ratio"],
            self.res["fair"]["disparate_impact_ratio"] - 0.05)

    def test_mitigations_cost_little_accuracy(self):
        biased = self.res["biased"]["accuracy"]
        fair = self.res["fair"]["accuracy"]
        adjusted = self.res["threshold_adjusted"]["accuracy"]
        self.assertGreaterEqual(fair, biased - 0.03)
        self.assertGreaterEqual(adjusted, fair - 0.03)

    def test_biased_model_leans_on_proxy(self):
        coef = self.res["biased_coefficients"]["network_score"]
        self.assertGreater(abs(coef), 0.2,
                           "biased model should weight the proxy feature")

    def test_cli_writes_results_json(self):
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "test_results_tmp.json")
        try:
            r = subprocess.run(
                [sys.executable, "fairness_audit.py", "--n", "1000",
                 "--seed", "3", "--out", out],
                cwd=os.path.dirname(os.path.abspath(__file__)),
                capture_output=True, text=True, check=True)
            self.assertIn("biased (proxy)", r.stdout)
            with open(out) as f:
                data = json.load(f)
            self.assertIn("biased", data)
            self.assertIn("threshold_adjusted", data)
            self.assertEqual(data["n_test"], 250)
        finally:
            if os.path.exists(out):
                os.remove(out)


if __name__ == "__main__":
    unittest.main()
