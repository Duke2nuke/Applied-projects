"""Tests for the from-scratch gradient boosting implementation."""

import unittest

import numpy as np

from gboost import GradientBoostingRegressor, RegressionTree
from run import make_friedman, r2, rmse, split


class TestRegressionTree(unittest.TestCase):
    def test_constant_target_predicts_the_constant(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 3))
        y = np.full(50, 7.5)
        tree = RegressionTree().fit(X, y)
        np.testing.assert_allclose(tree.predict(X), 7.5)

    def test_step_function_is_recovered(self):
        # y = 0 for x < 0.5, 10 for x >= 0.5 -- a depth-1 tree should nail it.
        X = np.linspace(0, 1, 100).reshape(-1, 1)
        y = np.where(X[:, 0] < 0.5, 0.0, 10.0)
        tree = RegressionTree(max_depth=1, min_samples_leaf=1,
                              min_samples_split=2).fit(X, y)
        np.testing.assert_allclose(tree.predict(X), y, atol=1e-9)

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            RegressionTree().predict(np.zeros((2, 2)))

    def test_empty_fit_raises(self):
        with self.assertRaises(ValueError):
            RegressionTree().fit(np.empty((0, 2)), np.empty(0))

    def test_importances_sum_to_one(self):
        X, y = make_friedman(200, seed=1)
        tree = RegressionTree(max_depth=3).fit(X, y)
        self.assertAlmostEqual(float(tree.feature_importances_.sum()), 1.0)


class TestGradientBoosting(unittest.TestCase):
    def setUp(self):
        X, y = make_friedman(400, seed=42)
        self.X_train, self.X_test, self.y_train, self.y_test = split(X, y)

    def test_train_loss_decreases(self):
        gbm = GradientBoostingRegressor(n_estimators=50, learning_rate=0.1,
                                        max_depth=3).fit(self.X_train, self.y_train)
        losses = gbm.train_loss_
        self.assertEqual(len(losses), 50)
        self.assertLess(losses[-1], losses[0])
        # Monotone non-increasing: each tree fits residuals, never hurts train fit.
        for prev, nxt in zip(losses, losses[1:]):
            self.assertLessEqual(nxt, prev + 1e-9)

    def test_beats_mean_baseline_by_a_lot(self):
        gbm = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
                                        max_depth=3).fit(self.X_train, self.y_train)
        pred = gbm.predict(self.X_test)
        self.assertGreater(r2(self.y_test, pred), 0.7)
        self.assertLess(rmse(self.y_test, pred),
                        rmse(self.y_test, np.full(len(self.y_test),
                                                   self.y_train.mean())))

    def test_beats_single_tree(self):
        tree = RegressionTree(max_depth=3).fit(self.X_train, self.y_train)
        gbm = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
                                        max_depth=3).fit(self.X_train, self.y_train)
        self.assertLess(rmse(self.y_test, gbm.predict(self.X_test)),
                        rmse(self.y_test, tree.predict(self.X_test)))

    def test_noise_features_get_low_importance(self):
        # Friedman #1: only features 0-4 matter; 5-9 are pure noise.
        gbm = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
                                        max_depth=3).fit(self.X_train, self.y_train)
        imp = gbm.feature_importances_
        self.assertGreater(imp[:5].sum(), 0.8)
        self.assertLess(imp[5:].sum(), 0.2)

    def test_deterministic_with_same_seed(self):
        kw = dict(n_estimators=30, learning_rate=0.1, max_depth=3,
                  subsample=0.8, random_state=123)
        a = GradientBoostingRegressor(**kw).fit(self.X_train, self.y_train)
        b = GradientBoostingRegressor(**kw).fit(self.X_train, self.y_train)
        np.testing.assert_array_equal(a.predict(self.X_test),
                                      b.predict(self.X_test))

    def test_early_stopping_truncates_trees(self):
        X_tr, X_val, y_tr, y_val = split(self.X_train, self.y_train,
                                         seed=7, test_frac=0.15)
        gbm = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                        max_depth=3, early_stopping_rounds=5,
                                        random_state=42)
        gbm.fit(X_tr, y_tr, X_val, y_val)
        self.assertLessEqual(gbm.n_trees_used_, 200)
        self.assertEqual(len(gbm.val_loss_), gbm.n_trees_used_)
        # Validation loss at the kept iteration is the best seen.
        self.assertAlmostEqual(gbm.val_loss_[-1], min(gbm.val_loss_))

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            GradientBoostingRegressor().predict(np.zeros((2, 2)))

    def test_single_row_predict_shape(self):
        gbm = GradientBoostingRegressor(n_estimators=10).fit(self.X_train,
                                                              self.y_train)
        pred = gbm.predict(self.X_test[0])
        self.assertEqual(pred.shape, (1,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
