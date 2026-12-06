"""Run the gradient-boosting experiments and write results.json.

Two datasets, same protocol each time (80/20 train/test split,
seed 42, and a validation slice taken from the training set for
early stopping):

1. Friedman #1 synthetic regression -- a known nonlinear function
   of the first 5 of 10 features, the rest pure noise. This checks
   the implementation recovers the real signal and ignores noise.
2. Diabetes (scikit-learn's bundled dataset, 442 patients) --
   a real regression task; runs only if scikit-learn is installed.

Models compared: mean baseline, a single depth-3 tree, our
from-scratch gradient boosting, and (when available) scikit-learn's
GradientBoostingRegressor with matching settings as a reference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gboost import GradientBoostingRegressor, RegressionTree

HERE = Path(__file__).resolve().parent


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r2(y_true, y_pred):
    y_true = np.asarray(y_true)
    ss_res = float(np.sum((y_true - np.asarray(y_pred)) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def make_friedman(n, seed=42, noise=1.0):
    """Friedman #1: y depends only on features 0-4; 5-9 are noise."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, 10))
    y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1])
         + 20 * (X[:, 2] - 0.5) ** 2
         + 10 * X[:, 3] + 5 * X[:, 4]
         + rng.normal(0, noise, n))
    return X, y


def split(X, y, seed=42, test_frac=0.2):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * test_frac)
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]


def run_experiment(name, X_train, y_train, X_test, y_test,
                   n_estimators=200, learning_rate=0.1, max_depth=3,
                   feature_names=None):
    """Train mean / single-tree / GBM (+ sklearn GBM) and score them."""
    # Validation slice for early stopping, carved out of the training set.
    X_tr, X_val, y_tr, y_val = split(X_train, y_train, seed=7, test_frac=0.15)

    results = {"dataset": name, "n_train": int(len(y_train)),
               "n_test": int(len(y_test))}

    mean_pred = np.full(len(y_test), y_train.mean())
    results["mean_baseline"] = {"rmse": rmse(y_test, mean_pred),
                                "r2": r2(y_test, mean_pred)}

    tree = RegressionTree(max_depth=max_depth, min_samples_leaf=5)
    tree.fit(X_tr, y_tr)
    results["single_tree"] = {"rmse": rmse(y_test, tree.predict(X_test)),
                              "r2": r2(y_test, tree.predict(X_test))}

    gbm = GradientBoostingRegressor(
        n_estimators=n_estimators, learning_rate=learning_rate,
        max_depth=max_depth, min_samples_leaf=5,
        early_stopping_rounds=25, random_state=42)
    gbm.fit(X_tr, y_tr, X_val, y_val)
    gbm_pred = gbm.predict(X_test)
    results["gradient_boosting_from_scratch"] = {
        "rmse": rmse(y_test, gbm_pred), "r2": r2(y_test, gbm_pred),
        "n_trees_used": gbm.n_trees_used_,
        "n_estimators_requested": n_estimators,
        "learning_rate": learning_rate, "max_depth": max_depth,
    }
    importances = gbm.feature_importances_
    order = np.argsort(importances)[::-1]
    names = feature_names or [f"x{i}" for i in range(X_train.shape[1])]
    results["top_features"] = [
        {"feature": names[i], "importance": round(float(importances[i]), 3)}
        for i in order[:5]
    ]
    results["train_mse_first_tree"] = round(gbm.train_loss_[0], 4)
    results["train_mse_last_tree"] = round(gbm.train_loss_[-1], 4)

    try:
        from sklearn.ensemble import GradientBoostingRegressor as SkGBM
        sk = SkGBM(n_estimators=n_estimators, learning_rate=learning_rate,
                   max_depth=max_depth, random_state=42)
        sk.fit(X_train, y_train)
        sk_pred = sk.predict(X_test)
        results["sklearn_gradient_boosting"] = {
            "rmse": rmse(y_test, sk_pred), "r2": r2(y_test, sk_pred)}
    except ImportError:
        results["sklearn_gradient_boosting"] = None
    return results


def main():
    all_results = {}

    X, y = make_friedman(1500, seed=42)
    X_train, X_test, y_train, y_test = split(X, y)
    all_results["friedman_synthetic"] = run_experiment(
        "friedman_synthetic", X_train, y_train, X_test, y_test,
        n_estimators=200, learning_rate=0.1, max_depth=3,
        feature_names=[f"x{i}" for i in range(10)])

    try:
        from sklearn.datasets import load_diabetes
        data = load_diabetes()
        Xd, yd = data.data, data.target
        X_train, X_test, y_train, y_test = split(Xd, yd)
        all_results["diabetes"] = run_experiment(
            "diabetes", X_train, y_train, X_test, y_test,
            n_estimators=300, learning_rate=0.05, max_depth=3,
            feature_names=list(data.feature_names))
    except ImportError:
        print("scikit-learn not installed: skipping the diabetes experiment "
              "(pip install scikit-learn to include it).")

    (HERE / "results.json").write_text(json.dumps(all_results, indent=2))
    for name, res in all_results.items():
        print(f"\n== {name} (train {res['n_train']}, test {res['n_test']}) ==")
        for model in ("mean_baseline", "single_tree",
                      "gradient_boosting_from_scratch",
                      "sklearn_gradient_boosting"):
            m = res[model]
            if m is None:
                print(f"  {model:32s} (skipped: scikit-learn not installed)")
                continue
            extra = ""
            if "n_trees_used" in m:
                extra = f"  [trees used {m['n_trees_used']}/{m['n_estimators_requested']}]"
            print(f"  {model:32s} RMSE {m['rmse']:8.3f}   R2 {m['r2']:7.4f}{extra}")
        print("  top features:",
              ", ".join(f"{f['feature']} {f['importance']}"
                        for f in res["top_features"]))
        print(f"  train MSE: first tree {res['train_mse_first_tree']} -> "
              f"last tree {res['train_mse_last_tree']}")
    print("\nWrote results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
