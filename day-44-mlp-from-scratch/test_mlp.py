"""Tests for the from-scratch MLP (mlp.py). Run: python -m unittest test_mlp -v"""

import os
import tempfile
import unittest

import numpy as np

from mlp import MLPClassifier, _relu, _softmax


def make_blobs(seed=0, n=120):
    """Two well-separated 2D Gaussian blobs, labels 0/1."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal([-2, -2], 0.8, size=(n // 2, 2))
    x1 = rng.normal([2, 2], 0.8, size=(n // 2, 2))
    X = np.vstack([x0, x1])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


class TestActivations(unittest.TestCase):
    def test_relu(self):
        np.testing.assert_array_equal(_relu(np.array([-1.0, 0.0, 2.0])),
                                      np.array([0.0, 0.0, 2.0]))

    def test_softmax_rows_sum_to_one(self):
        p = _softmax(np.array([[1.0, 2.0, 3.0], [-5.0, 0.0, 5.0]]))
        np.testing.assert_allclose(p.sum(axis=1), [1.0, 1.0], atol=1e-12)
        self.assertTrue((p >= 0).all())

    def test_softmax_stable_on_large_values(self):
        p = _softmax(np.array([[1000.0, 1001.0]]))
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(axis=1), [1.0], atol=1e-12)


class TestTraining(unittest.TestCase):
    def test_loss_decreases_on_blobs(self):
        X, y = make_blobs()
        m = MLPClassifier(hidden_sizes=(8,), epochs=30, patience=None, seed=1)
        m.fit(X, y)
        losses = m.history_["train_loss"]
        self.assertLess(losses[-1], losses[0] * 0.5)
        self.assertGreater(m.score(X, y), 0.95)

    def test_overfits_tiny_subset(self):
        X, y = make_blobs(n=20)
        m = MLPClassifier(hidden_sizes=(16,), epochs=200, patience=None,
                          lr=0.1, seed=2)
        m.fit(X, y)
        self.assertEqual(m.score(X, y), 1.0)

    def test_deterministic_with_fixed_seed(self):
        X, y = make_blobs()
        a = MLPClassifier(hidden_sizes=(8,), epochs=10, patience=None, seed=7)
        b = MLPClassifier(hidden_sizes=(8,), epochs=10, patience=None, seed=7)
        a.fit(X, y)
        b.fit(X, y)
        np.testing.assert_array_equal(a.predict(X), b.predict(X))

    def test_two_hidden_layers(self):
        X, y = make_blobs()
        m = MLPClassifier(hidden_sizes=(16, 8), epochs=30, patience=None,
                          seed=3)
        m.fit(X, y)
        self.assertGreater(m.score(X, y), 0.95)

    def test_early_stopping_truncates_training(self):
        # Tiny separable set: loss saturates near zero within a few epochs,
        # so validation loss stops improving and patience triggers.
        X, y = make_blobs(n=20)
        m = MLPClassifier(hidden_sizes=(8,), epochs=100, patience=3,
                          lr=0.1, seed=4)
        m.fit(X, y, X, y)
        self.assertLess(m.n_epochs_run_, 100)
        self.assertEqual(len(m.history_["val_loss"]), m.n_epochs_run_)

    def test_predict_before_fit_raises(self):
        m = MLPClassifier()
        with self.assertRaises(ValueError):
            m.predict(np.zeros((2, 2)))

    def test_bad_inputs_raise(self):
        X, y = make_blobs()
        with self.assertRaises(ValueError):
            MLPClassifier(hidden_sizes=()).fit(X, y)
        with self.assertRaises(ValueError):
            MLPClassifier(lr=0).fit(X, y)
        with self.assertRaises(ValueError):
            MLPClassifier().fit(X, y[:5])

    def test_save_load_roundtrip(self):
        X, y = make_blobs()
        m = MLPClassifier(hidden_sizes=(8,), epochs=10, patience=None, seed=5)
        m.fit(X, y)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model.npz")
            m.save(path)
            m2 = MLPClassifier.load(path)
        np.testing.assert_array_equal(m.predict(X), m2.predict(X))

    def test_gradient_check(self):
        """Numerical gradient vs backprop on a tiny network (seed 42)."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(5, 3))
        y = np.array([0, 1, 2, 1, 0])
        m = MLPClassifier(hidden_sizes=(4,), lr=0.01, seed=42)
        weights, biases = m._init_params(3, 3, np.random.default_rng(0))
        from mlp import _one_hot
        y_oh = _one_hot(y, 3)
        gw, gb = m._gradients(X, y_oh, weights, biases)
        eps = 1e-6
        for layer in range(len(weights)):
            for i in range(weights[layer].shape[0]):
                for j in range(weights[layer].shape[1]):
                    orig = weights[layer][i, j]
                    weights[layer][i, j] = orig + eps
                    lp = m._loss(m._forward(X, weights, biases)[0][-1],
                                 y_oh, weights)
                    weights[layer][i, j] = orig - eps
                    lm = m._loss(m._forward(X, weights, biases)[0][-1],
                                 y_oh, weights)
                    weights[layer][i, j] = orig
                    numeric = (lp - lm) / (2 * eps)
                    self.assertAlmostEqual(numeric, gw[layer][i, j],
                                           places=4)


if __name__ == "__main__":
    unittest.main()
