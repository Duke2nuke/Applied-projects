#!/usr/bin/env python3
"""Tests for calibration.py. Run: python3 -m unittest -v"""

import json
import math
import random
import subprocess
import sys
import unittest

from calibration import (
    apply_isotonic,
    auc,
    brier,
    calibration_size_sweep,
    ece,
    fit_isotonic,
    fit_platt,
    fit_temperature,
    log_loss,
    logit,
    make_split,
    reliability_table,
    run_experiment,
    sigmoid,
)


class TestBasics(unittest.TestCase):
    def test_sigmoid_logit_round_trip(self):
        for p in (0.01, 0.25, 0.5, 0.9, 0.99):
            self.assertAlmostEqual(sigmoid(logit(p)), p, places=9)

    def test_sigmoid_extremes_do_not_overflow(self):
        self.assertEqual(sigmoid(1000.0), 1.0)
        self.assertEqual(sigmoid(-1000.0), 0.0)


class TestMetrics(unittest.TestCase):
    def test_ece_zero_when_perfectly_calibrated(self):
        # Half the 0.5 predictions are positive: bin mean == frequency.
        probs = [0.5] * 100
        labels = [1] * 50 + [0] * 50
        self.assertAlmostEqual(ece(probs, labels), 0.0, places=12)

    def test_ece_known_value(self):
        # All in the 0.9-1.0 bin: predicted 0.9, observed 0.5 -> ECE 0.4.
        probs = [0.9] * 10
        labels = [1] * 5 + [0] * 5
        self.assertAlmostEqual(ece(probs, labels), 0.4, places=12)

    def test_brier_and_log_loss_known_values(self):
        self.assertAlmostEqual(brier([1.0, 0.0], [1, 0]), 0.0, places=12)
        self.assertAlmostEqual(brier([0.5, 0.5], [1, 0]), 0.25, places=12)
        self.assertAlmostEqual(log_loss([0.5, 0.5], [1, 0]),
                               math.log(2), places=12)

    def test_auc_perfect_reversed_and_tied(self):
        self.assertEqual(auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertEqual(auc([0.5, 0.5], [1, 0]), 0.5)

    def test_reliability_table_counts_sum_to_n(self):
        rng = random.Random(0)
        probs = [rng.random() for _ in range(500)]
        labels = [rng.randint(0, 1) for _ in range(500)]
        rows = reliability_table(probs, labels)
        self.assertEqual(sum(r["count"] for r in rows), 500)


class TestCalibrators(unittest.TestCase):
    def test_temperature_recovers_known_inflation(self):
        # Noiseless case: labels sampled from sigmoid(z), model logit
        # is exactly 2.5 * z, so fitted T should land near 2.5.
        rng = random.Random(3)
        logits, labels = make_split(rng, 20000, overconfidence=2.5, noise=0.0)
        t = fit_temperature(logits, labels)
        self.assertAlmostEqual(t, 2.5, delta=0.25)

    def test_temperature_of_calibrated_model_near_one(self):
        rng = random.Random(4)
        logits, labels = make_split(rng, 20000, overconfidence=1.0, noise=0.0)
        self.assertAlmostEqual(fit_temperature(logits, labels), 1.0, delta=0.15)

    def test_platt_recovers_inverse_slope(self):
        rng = random.Random(5)
        logits, labels = make_split(rng, 20000, overconfidence=2.0, noise=0.0)
        a, b = fit_platt(logits, labels)
        self.assertAlmostEqual(a, 0.5, delta=0.08)
        self.assertAlmostEqual(b, 0.0, delta=0.15)

    def test_platt_does_not_diverge_on_tiny_sample(self):
        # Regression test: undamped Newton sent a to ~1.6 million on
        # this exact split. The line search must keep it sane.
        rng = random.Random(42)
        logits, labels = make_split(rng, 100, overconfidence=2.2, noise=0.5)
        a, b = fit_platt(logits, labels)
        self.assertLess(abs(a), 10.0)
        self.assertLess(abs(b), 10.0)

    def test_isotonic_pava_known_example(self):
        # Labels 1,0,1 at increasing probs: first two pool to 0.5.
        model = fit_isotonic([0.1, 0.2, 0.3], [1, 0, 1])
        out = apply_isotonic(model, [0.1, 0.2, 0.3])
        self.assertAlmostEqual(out[0], 0.5, places=9)
        self.assertAlmostEqual(out[1], 0.5, places=9)
        self.assertGreater(out[2], 0.99)

    def test_isotonic_output_is_non_decreasing(self):
        rng = random.Random(6)
        logits, labels = make_split(rng, 1000, overconfidence=2.2, noise=0.5)
        model = fit_isotonic([sigmoid(z) for z in logits], labels)
        grid = [i / 100 for i in range(101)]
        out = apply_isotonic(model, grid)
        for earlier, later in zip(out, out[1:]):
            self.assertLessEqual(earlier, later + 1e-12)

    def test_isotonic_clamps_outside_training_range(self):
        model = fit_isotonic([0.4, 0.6], [0, 1])
        self.assertGreater(apply_isotonic(model, [0.0])[0], 0.0)
        self.assertLess(apply_isotonic(model, [1.0])[0], 1.0)


class TestExperiment(unittest.TestCase):
    def test_default_run_calibration_helps_and_keeps_ranking(self):
        result = run_experiment()
        m = result["test_metrics"]
        raw = m["raw (uncalibrated)"]
        for name in ("temperature scaling", "platt scaling",
                     "isotonic regression"):
            self.assertLess(m[name]["ece"], raw["ece"] / 2, name)
            self.assertLess(m[name]["log_loss"], raw["log_loss"], name)
        # Monotone recalibration cannot change the ranking.
        self.assertAlmostEqual(m["temperature scaling"]["auc"],
                               raw["auc"], places=9)
        self.assertAlmostEqual(m["platt scaling"]["auc"],
                               raw["auc"], places=9)
        # Temperature preserves the sign of the logit, so accuracy at
        # 0.5 is untouched even though the probabilities change a lot.
        self.assertAlmostEqual(m["temperature scaling"]["accuracy"],
                               raw["accuracy"], places=12)

    def test_fitted_temperature_near_true_inflation(self):
        result = run_experiment()
        self.assertAlmostEqual(result["fitted"]["temperature"], 2.2,
                               delta=0.35)

    def test_experiment_is_deterministic(self):
        first = run_experiment(n_cal=500, n_test=1000)
        second = run_experiment(n_cal=500, n_test=1000)
        self.assertEqual(first["test_metrics"], second["test_metrics"])

    def test_sweep_shares_one_test_split(self):
        rows = calibration_size_sweep(sizes=(100, 2000), n_test=2000)
        # Raw ECE identical across sizes proves the test split is shared.
        self.assertEqual(rows[0]["ece"]["raw (uncalibrated)"],
                         rows[1]["ece"]["raw (uncalibrated)"])
        for row in rows:
            self.assertLess(row["ece"]["temperature scaling"],
                            row["ece"]["raw (uncalibrated)"])


class TestCli(unittest.TestCase):
    def test_cli_json_output(self):
        proc = subprocess.run(
            [sys.executable, "calibration.py", "--json",
             "--n-cal", "500", "--n-test", "1000"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("test_metrics", payload["experiment"])
        self.assertEqual(len(payload["size_sweep"]), 4)

    def test_cli_rejects_tiny_splits(self):
        proc = subprocess.run(
            [sys.executable, "calibration.py", "--n-cal", "5"],
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
