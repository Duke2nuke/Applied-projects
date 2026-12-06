# Day 41 — Gradient Boosting from Scratch (Day B: AI/ML Python)

Gradient-boosted regression trees, implemented from scratch in
numpy — no ML library used to train or predict. A CART regression
tree (exact squared-error splits via sorted prefix sums) plus a
booster that fits each new tree to the residuals of the ensemble
so far, with shrinkage (learning rate), row subsampling, and early
stopping on a validation set.

## Problem

A single decision tree is a weak regressor: it is high-variance
and plateaus early. Gradient boosting fixes that by building trees
sequentially, each one correcting the errors of all the trees
before it — it is the algorithm behind XGBoost / LightGBM, the
default winner on most tabular problems. The point of this project
is to understand it by building it, not by calling it.

## Approach

- `gboost.py` — `RegressionTree`: best split found exactly by
  sorting each feature once and scoring every split between
  distinct values with cumulative sums (O(n log n) per feature).
  `GradientBoostingRegressor`: initial prediction = mean of y,
  then each round fits a tree to the residuals and adds
  `learning_rate * tree.predict(X)`. Tracks train/validation MSE
  per round; early stopping keeps the best iteration's trees.
  Feature importances = total split gain per feature, normalised.
- `run.py` — two experiments, same protocol (80/20 train/test,
  seed 42; a 15% validation slice of the training set for early
  stopping): Friedman #1 synthetic data (y depends only on
  features x0–x4 of 10) and the scikit-learn bundled diabetes
  dataset (442 patients; runs only if scikit-learn is installed).
  Baselines: mean predictor, a single depth-3 tree, and
  scikit-learn's `GradientBoostingRegressor` with matching settings
  as a reference implementation.
- `test_gboost.py` — 13 tests (tree recovers a step function,
  train loss decreases monotonically, boosting beats a single
  tree and the mean baseline, noise features get low importance,
  determinism with a fixed seed, early stopping truncates trees).

## Results (actually run, 2026-12-06)

Friedman #1 synthetic, 1,200 train / 300 test:

| model | RMSE | R² |
|---|---|---|
| Mean baseline | 5.058 | −0.002 |
| Single depth-3 tree | 3.180 | 0.604 |
| **Gradient boosting, from scratch** (200 trees max, lr 0.1, early stopped at 179) | **1.450** | **0.918** |
| scikit-learn GradientBoostingRegressor (same settings) | 1.473 | 0.915 |

Top features recovered are exactly the true ones — x0–x4 with
importances 0.20 / 0.20 / 0.17 / 0.14 / 0.13 — while the five
pure-noise features share almost nothing. Train MSE falls
22.65 → 0.51 across the rounds.

Diabetes (real data), 354 train / 88 test:

| model | RMSE | R² |
|---|---|---|
| Mean baseline | 76.629 | −0.031 |
| Single depth-3 tree | 68.760 | 0.170 |
| **Gradient boosting, from scratch** (300 trees max, lr 0.05, early stopped at 44) | **60.737** | **0.352** |
| scikit-learn GradientBoostingRegressor (same settings) | 62.879 | 0.306 |

Top features: bmi 0.36, s5 0.27, bp 0.11 — the known drivers of
diabetes progression in this dataset.

Honest note on the sklearn comparison: the sklearn runs used the
same `n_estimators` / learning rate / depth but **no early
stopping**, so they trained all 200/300 trees and overfit
slightly more. The gap is mostly early stopping doing its job,
not our implementation being better than sklearn's — the real
result is that a from-scratch implementation matches the library
within noise (Friedman RMSE 1.450 vs 1.473).

## How to run

```bash
pip install -r requirements.txt   # numpy only is required;
                                  # scikit-learn is optional
python run.py                     # prints both experiments, writes results.json
python -m unittest test_gboost -v # 13 tests
```

Without scikit-learn, `run.py` still runs the full Friedman
experiment and skips diabetes with a note.

## 2-minute explainer

**Problem:** a single decision tree underfits tabular regression
and is noisy. **Approach:** gradient boosting — start from the
mean, then repeatedly fit a small depth-3 tree to the current
residuals and add a shrunken copy of it to the ensemble, stopping
early when validation error stops improving. The tree itself is
built from scratch: for each feature I sort the values once and
score every possible split with cumulative sums, which finds the
exact best squared-error split. **Results:** on synthetic Friedman
data the booster reaches R² 0.92 versus 0.60 for a single tree,
recovers exactly the five true features, and matches scikit-learn's
own booster (RMSE 1.45 vs 1.47); on the real diabetes dataset it
reaches R² 0.35, again matching sklearn. **Limits:** squared loss
only (no classification, no other losses); exact split search is
O(n log n) per feature per node, so it is slower than histogram
methods on large data; no missing-value handling and no
categorical support — the point is understanding the algorithm,
not beating XGBoost.

## Limits

- Regression only; no classifier, no quantile / Huber loss.
- Exact split search is fine at this scale (hundreds–thousands of
  rows) but would be slow on large datasets — production boosters
  use histogram binning.
- No handling of missing values or categorical features.
- Diabetes is a small dataset (442 rows); R² 0.35 is a property of
  the data, not of the implementation.
