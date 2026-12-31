import unittest

import numpy as np

from benchmark import (
    evaluate_model,
    expected_calibration_error,
    failure_slices,
    load_data,
    make_models,
    render_markdown,
    run,
    tune_logistic_c,
)


class TestBenchmark(unittest.TestCase):
    def test_split_is_deterministic_and_stratified(self):
        _, _, _, y_train_a, y_test_a = load_data(seed=42)
        _, _, _, y_train_b, y_test_b = load_data(seed=42)
        np.testing.assert_array_equal(y_test_a, y_test_b)
        # Stratified: class rates in train and test stay close.
        self.assertAlmostEqual(y_train_a.mean(), y_test_a.mean(), delta=0.03)

    def test_scaler_is_inside_pipeline(self):
        for model in make_models().values():
            self.assertEqual(model.steps[0][0], "scaler")

    def test_ece_perfect_and_bad(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])), 0.0)
        self.assertGreater(expected_calibration_error(y, np.array([0.9, 0.9, 0.1, 0.1])), 0.5)

    def test_evaluate_model_metrics_in_range(self):
        _, X_train, X_test, y_train, y_test = load_data(seed=42)
        model = make_models()["logistic_regression"]
        result = evaluate_model("logistic_regression", model, X_train, y_train, X_test, y_test, 42)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            self.assertTrue(0.0 <= result[key] <= 1.0, key)
        c = result["confusion"]
        self.assertEqual(c["tn"] + c["fp"] + c["fn"] + c["tp"], len(y_test))
        self.assertGreater(result["latency_ms_per_sample_median"], 0)

    def test_failure_slices_cover_test_set(self):
        bunch, X_train, X_test, y_train, y_test = load_data(seed=42)
        model = make_models()["random_forest"].fit(X_train, y_train)
        slices = failure_slices(model, X_test, y_test, bunch.feature_names)
        self.assertEqual(sum(s["n"] for s in slices), len(y_test))

    def test_tuning_uses_cv_and_returns_grid_value(self):
        _, X_train, _, y_train, _ = load_data(seed=42)
        tuning = tune_logistic_c(X_train, y_train, seed=42)
        self.assertIn(tuning["best_c"], [0.01, 0.1, 1.0, 10.0, 100.0])
        self.assertTrue(0.0 <= tuning["cv_f1_at_best_c"] <= 1.0)

    def test_full_run_and_markdown(self):
        report = run(seed=42)
        self.assertEqual(len(report["results"]), 4)
        self.assertIn(report["best_model_by_f1"], [r["model"] for r in report["results"]])
        md = render_markdown(report)
        self.assertIn("Failure slices", md)
        for r in report["results"]:
            self.assertIn(r["model"], md)


if __name__ == "__main__":
    unittest.main()
