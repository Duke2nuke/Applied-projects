"""Gradient-boosted regression trees, from scratch (numpy only).

A CART regression tree (squared-error splits, found exactly with
prefix sums) plus a gradient boosting regressor on top of it: each
new tree fits the negative gradient of the squared loss -- i.e. the
residuals -- and is added with a shrinkage factor (learning rate).

No scikit-learn needed to train or predict. scikit-learn is used
only by the optional comparison in run.py, if it is installed.
"""

from __future__ import annotations

import numpy as np


class _Node:
    """One node of a regression tree: leaf (value) or split."""

    __slots__ = ("value", "feature", "threshold", "left", "right", "n_samples")

    def __init__(self, value=None, feature=None, threshold=None,
                 left=None, right=None, n_samples=0):
        self.value = value            # leaf prediction (mean of y) or None
        self.feature = feature        # split feature index or None
        self.threshold = threshold    # split threshold or None
        self.left = left
        self.right = right
        self.n_samples = n_samples


def _sse(total_sum, total_sq, n):
    """Sum of squared errors around the mean, from sums."""
    if n == 0:
        return 0.0
    return max(total_sq - total_sum * total_sum / n, 0.0)


def _best_split(X, y, min_samples_leaf):
    """Best (gain, feature, threshold) split by squared-error reduction.

    For each feature, sorts the values once and evaluates every split
    between distinct values with cumulative sums -- exact, O(n log n).
    Returns None when no split improves on the leaf.
    """
    n, n_features = X.shape
    total_sum = float(y.sum())
    total_sq = float((y * y).sum())
    total_sse = _sse(total_sum, total_sq, n)
    if total_sse <= 1e-12:
        return None

    best_gain = 0.0
    best = None
    for j in range(n_features):
        order = np.argsort(X[:, j], kind="mergesort")
        xs = X[order, j]
        ys = y[order]
        cum = np.cumsum(ys)
        cum_sq = np.cumsum(ys * ys)
        # Split after position i: left = elements 0..i, right = i+1..n-1.
        # Valid only between distinct x values and with enough samples.
        left_n = np.arange(1, n)
        right_n = n - left_n
        valid = (xs[:-1] != xs[1:]) & (left_n >= min_samples_leaf) \
            & (right_n >= min_samples_leaf)
        if not valid.any():
            continue
        left_sse = cum_sq[:-1] - cum[:-1] ** 2 / left_n
        right_sse = (total_sq - cum_sq[:-1]) \
            - (total_sum - cum[:-1]) ** 2 / right_n
        gain = total_sse - left_sse - right_sse
        gain = np.where(valid, gain, -np.inf)
        i = int(np.argmax(gain))
        if gain[i] > best_gain:
            best_gain = float(gain[i])
            best = (best_gain, j, float((xs[i] + xs[i + 1]) / 2.0))
    return best


class RegressionTree:
    """A small CART regression tree (squared-error splits)."""

    def __init__(self, max_depth=3, min_samples_leaf=5, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.root_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be (n_samples, n_features), y (n_samples,)")
        if len(y) == 0:
            raise ValueError("cannot fit on empty data")
        self.n_features_in_ = X.shape[1]
        self._importances = np.zeros(X.shape[1])
        self.root_ = self._grow(X, y, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 \
            else self._importances
        return self

    def _grow(self, X, y, depth):
        node = _Node(value=float(y.mean()), n_samples=len(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return node
        split = _best_split(X, y, self.min_samples_leaf)
        if split is None:
            return node
        gain, feature, threshold = split
        left_mask = X[:, feature] <= threshold
        if left_mask.sum() < self.min_samples_leaf \
                or (~left_mask).sum() < self.min_samples_leaf:
            return node
        self._importances[feature] += gain
        node.feature = feature
        node.threshold = threshold
        node.value = None
        node.left = self._grow(X[left_mask], y[left_mask], depth + 1)
        node.right = self._grow(X[~left_mask], y[~left_mask], depth + 1)
        return node

    def predict(self, X):
        if self.root_ is None:
            raise RuntimeError("tree is not fitted yet")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        out = np.empty(len(X))
        for i, row in enumerate(X):
            node = self.root_
            while node.value is None:
                node = node.left if row[node.feature] <= node.threshold \
                    else node.right
            out[i] = node.value
        return out


class GradientBoostingRegressor:
    """Gradient boosting for squared loss, built from RegressionTree.

    Parameters
    ----------
    n_estimators : max number of trees.
    learning_rate : shrinkage applied to each tree's contribution.
    max_depth, min_samples_leaf : passed to each tree.
    subsample : fraction of rows sampled (without replacement) per tree.
    early_stopping_rounds : if set, needs a validation set passed to
        fit(); stops when validation MSE has not improved for this many
        rounds and keeps the best iteration's trees.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=5, min_samples_split=10, subsample=1.0,
                 random_state=None, early_stopping_rounds=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.subsample = subsample
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be (n_samples, n_features), y (n_samples,)")
        if len(y) == 0:
            raise ValueError("cannot fit on empty data")
        self.n_features_in_ = X.shape[1]
        self.init_ = float(y.mean())
        n = len(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        self.train_loss_ = []
        self.val_loss_ = []
        F = np.full(n, self.init_)
        F_val = None
        if X_val is not None and y_val is not None:
            F_val = np.full(len(y_val), self.init_)
            y_val = np.asarray(y_val, dtype=float)

        best_val = float("inf")
        best_iter = -1
        rounds_without_improvement = 0
        for _ in range(self.n_estimators):
            residual = y - F
            if self.subsample < 1.0:
                idx = rng.choice(n, size=max(1, int(self.subsample * n)),
                                 replace=False)
            else:
                idx = slice(None)
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
            )
            tree.fit(X[idx], residual[idx])
            self.trees_.append(tree)
            F = F + self.learning_rate * tree.predict(X)
            self.train_loss_.append(float(np.mean((y - F) ** 2)))
            if F_val is not None:
                F_val = F_val + self.learning_rate * tree.predict(X_val)
                val_mse = float(np.mean((y_val - F_val) ** 2))
                self.val_loss_.append(val_mse)
                if val_mse < best_val - 1e-12:
                    best_val = val_mse
                    best_iter = len(self.trees_) - 1
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                    if self.early_stopping_rounds is not None and \
                            rounds_without_improvement >= self.early_stopping_rounds:
                        break
        if F_val is not None and best_iter >= 0:
            self.trees_ = self.trees_[:best_iter + 1]
            self.train_loss_ = self.train_loss_[:best_iter + 1]
            self.val_loss_ = self.val_loss_[:best_iter + 1]
        self.n_trees_used_ = len(self.trees_)
        importances = np.zeros(self.n_features_in_)
        for tree in self.trees_:
            importances += tree.feature_importances_
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 \
            else importances
        return self

    def predict(self, X):
        if not getattr(self, "trees_", None):
            raise RuntimeError("model is not fitted yet")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        out = np.full(len(X), self.init_)
        for tree in self.trees_:
            out = out + self.learning_rate * tree.predict(X)
        return out
