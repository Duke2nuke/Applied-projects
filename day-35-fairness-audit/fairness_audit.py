"""Day 35 — fairness-audit: Bias Audit for a Binary Classifier (Day B: AI/ML Python).

Trains a from-scratch logistic-regression hiring-screening model on
SYNTHETIC applicant data (clearly labelled, fictional — no real people,
no real hiring decisions), then audits it for group fairness:

  * demographic parity difference (selection-rate gap)
  * disparate impact ratio (the "four-fifths rule": >= 0.80 passes)
  * equal opportunity difference (true-positive-rate gap)
  * accuracy gap between groups

Three model variants are compared on the same held-out test set:

  1. biased  — uses `network_score`, a proxy feature that is correlated
               with the protected group but NOT with true qualification.
  2. fair    — the same model with the proxy feature dropped.
  3. adjusted — the fair model with a per-group decision threshold,
               chosen so both groups are selected at the same rate.

Run:  python fairness_audit.py [--n 4000] [--seed 42] [--out results.json]
Test: python -m unittest test_fairness_audit -v
Requires: numpy only (see requirements.txt).
"""

import argparse
import json
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Synthetic data (fictional applicants; nothing here describes real people)
# ---------------------------------------------------------------------------

FEATURE_NAMES = ["skill_score", "experience_years", "education_score",
                 "interview_score", "network_score"]
# network_score is the proxy: correlated with group, not with qualification.
PROXY_INDEX = 4


def generate_data(n=4000, seed=42):
    """Return (X, y_true, y_hist, group) for n fictional applicants.

    Qualification depends on skill, experience, education and interview
    only. `group` (0/1) is a protected attribute that plays no part in
    true qualification (`y_true`). `network_score` is higher for group 1
    on average and is unrelated to qualification — that is the planted
    proxy. `y_hist` is the *historical hiring decision* used for
    training: identical to `y_true` for group 1, but 35% of qualified
    group-0 applicants were historically rejected — the bias the audit
    must surface. Models are trained on `y_hist` and audited against
    `y_true`, the standard fairness-audit setup.
    """
    rng = np.random.default_rng(seed)
    group = (rng.random(n) < 0.5).astype(int)

    skill = np.clip(rng.normal(0.55, 0.18, n), 0.0, 1.0)
    experience = np.clip(rng.normal(6.0, 3.5, n), 0.0, 15.0)
    education = np.clip(rng.normal(0.60, 0.20, n), 0.0, 1.0)
    interview = np.clip(rng.normal(0.55, 0.20, n), 0.0, 1.0)
    # Proxy: group 1 averages 0.65, group 0 averages 0.35.
    network = np.clip(
        rng.normal(np.where(group == 1, 0.65, 0.35), 0.15, n), 0.0, 1.0)

    # Intercept chosen so ~40% of applicants are truly qualified.
    # Weights are large enough that qualification is learnable from the
    # features (a sharp boundary), not mostly label noise.
    logit = (-6.3 + 4.0 * skill + 0.18 * experience
             + 2.0 * education + 2.5 * interview)
    prob = 1.0 / (1.0 + np.exp(-logit))
    y_true = (rng.random(n) < prob).astype(int)

    y_hist = y_true.copy()
    flip = (group == 0) & (y_true == 1) & (rng.random(n) < 0.35)
    y_hist[flip] = 0

    X = np.column_stack([skill, experience, education, interview, network])
    return X, y_true, y_hist, group


def train_test_split(X, y_true, y_hist, group, test_frac=0.25, seed=42):
    rng = np.random.default_rng(seed + 1)
    idx = rng.permutation(len(y_true))
    n_test = int(len(y_true) * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return (X[train_idx], y_true[train_idx], y_hist[train_idx],
            group[train_idx],
            X[test_idx], y_true[test_idx], y_hist[test_idx],
            group[test_idx])


# ---------------------------------------------------------------------------
# Logistic regression from scratch (numpy, gradient descent, L2)
# ---------------------------------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    def __init__(self, lr=0.5, epochs=500, l2=0.01):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        for _ in range(self.epochs):
            p = sigmoid(Xs @ self.coef_ + self.intercept_)
            err = p - y
            grad_w = (Xs.T @ err) / n + self.l2 * self.coef_
            grad_b = err.mean()
            self.coef_ -= self.lr * grad_w
            self.intercept_ -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        return sigmoid(Xs @ self.coef_ + self.intercept_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Fairness metrics (binary protected attribute, groups 0 and 1)
# ---------------------------------------------------------------------------

def _rates(y_true, y_pred, group):
    """Per-group selection rate, TPR and accuracy; returns dict."""
    out = {}
    for g in (0, 1):
        mask = group == g
        yt, yp = y_true[mask], y_pred[mask]
        out[g] = {
            "n": int(mask.sum()),
            "selection_rate": float(yp.mean()),
            "tpr": float(yp[yt == 1].mean()) if (yt == 1).any() else 0.0,
            "accuracy": float((yp == yt).mean()),
        }
    return out


def audit(y_true, y_pred, group):
    """Compute fairness metrics. Returns a JSON-serialisable dict."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    group = np.asarray(group)
    r = _rates(y_true, y_pred, group)
    sr0, sr1 = r[0]["selection_rate"], r[1]["selection_rate"]
    # Disparate impact ratio, symmetric: the lower selection rate over
    # the higher one. 1.0 is perfect parity; < 0.80 fails the
    # four-fifths rule whichever group is disadvantaged.
    di = min(sr0, sr1) / max(sr0, sr1) if max(sr0, sr1) > 0 else 1.0
    metrics = {
        "accuracy": float((y_pred == y_true).mean()),
        "selection_rate_group0": sr0,
        "selection_rate_group1": sr1,
        "demographic_parity_difference": sr1 - sr0,
        "disparate_impact_ratio": di,
        "equal_opportunity_difference": r[1]["tpr"] - r[0]["tpr"],
        "accuracy_group0": r[0]["accuracy"],
        "accuracy_group1": r[1]["accuracy"],
        "accuracy_gap": r[1]["accuracy"] - r[0]["accuracy"],
        "n_group0": r[0]["n"],
        "n_group1": r[1]["n"],
    }
    metrics["verdict"] = verdict(metrics)
    return metrics


def verdict(m):
    """PASS under the common working thresholds, else FAIL.

    Four-fifths rule: disparate impact ratio >= 0.80; parity and
    opportunity gaps within +/-0.10. These are audit conventions, not
    law — the numbers, not the label, are the finding.
    """
    ok = (m["disparate_impact_ratio"] >= 0.80
          and abs(m["demographic_parity_difference"]) <= 0.10
          and abs(m["equal_opportunity_difference"]) <= 0.10)
    return "PASS" if ok else "FAIL"


def adjusted_thresholds(model, X, group, target_rate):
    """Per-group thresholds that select each group at ~target_rate.

    Post-processing mitigation: for each group, pick the threshold whose
    selection rate on the training data is closest to the target rate.
    """
    proba = model.predict_proba(X)
    thresholds = {}
    for g in (0, 1):
        p = np.sort(proba[group == g])[::-1]
        k = max(1, int(round(target_rate * len(p))))
        thresholds[g] = float(p[k - 1])
    return thresholds


def predict_with_thresholds(model, X, group, thresholds):
    proba = model.predict_proba(X)
    thr = np.array([thresholds[int(g)] for g in group])
    return (proba >= thr).astype(int)


# ---------------------------------------------------------------------------
# Full audit run
# ---------------------------------------------------------------------------

def run_all(n=4000, seed=42):
    X, y_true, y_hist, group = generate_data(n=n, seed=seed)
    (Xtr, ytr_true, ytr_hist, gtr,
     Xte, yte_true, _, gte) = train_test_split(X, y_true, y_hist, group,
                                               seed=seed)

    # Train on historical decisions (y_hist); audit against true
    # qualification (y_true) on the held-out set.
    biased = LogisticRegression().fit(Xtr, ytr_hist)
    fair = LogisticRegression().fit(Xtr[:, :PROXY_INDEX], ytr_hist)

    biased_pred = biased.predict(Xte)
    fair_pred = fair.predict(Xte[:, :PROXY_INDEX])

    # Target rate: the fair model's overall selection rate on TRAIN data.
    target_rate = float(fair.predict(Xtr[:, :PROXY_INDEX]).mean())
    thresholds = adjusted_thresholds(
        fair, Xtr[:, :PROXY_INDEX], gtr, target_rate)
    adjusted_pred = predict_with_thresholds(
        fair, Xte[:, :PROXY_INDEX], gte, thresholds)

    return {
        "n_train": int(len(ytr_true)),
        "n_test": int(len(yte_true)),
        "seed": seed,
        "train_positive_rate_group0": float(ytr_hist[gtr == 0].mean()),
        "train_positive_rate_group1": float(ytr_hist[gtr == 1].mean()),
        "true_positive_rate_group0": float(ytr_true[gtr == 0].mean()),
        "true_positive_rate_group1": float(ytr_true[gtr == 1].mean()),
        "target_selection_rate": target_rate,
        "thresholds": {str(k): v for k, v in thresholds.items()},
        "biased": audit(yte_true, biased_pred, gte),
        "fair": audit(yte_true, fair_pred, gte),
        "threshold_adjusted": audit(yte_true, adjusted_pred, gte),
        "biased_coefficients": {
            name: round(float(c), 3)
            for name, c in zip(FEATURE_NAMES, biased.coef_)},
        "fair_coefficients": {
            name: round(float(c), 3)
            for name, c in zip(FEATURE_NAMES[:PROXY_INDEX], fair.coef_)},
    }


def _row(label, m):
    return (f"{label:<20} {m['accuracy']:.3f}   "
            f"{m['selection_rate_group0']:.3f}  {m['selection_rate_group1']:.3f}  "
            f"{m['demographic_parity_difference']:+.3f}   "
            f"{m['disparate_impact_ratio']:.3f}   "
            f"{m['equal_opportunity_difference']:+.3f}   {m['verdict']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args(argv)

    res = run_all(n=args.n, seed=args.seed)
    print(f"Fairness audit — {args.n} synthetic applicants "
          f"(seed {args.seed}), test n={res['n_test']}")
    print("variant              acc    sel0   sel1   DPD     DI     EOD    verdict")
    print(_row("biased (proxy)", res["biased"]))
    print(_row("fair (no proxy)", res["fair"]))
    print(_row("threshold-adjusted", res["threshold_adjusted"]))
    print(f"\nPer-group thresholds (adjusted): {res['thresholds']}")
    print("Biased model coefficients:", res["biased_coefficients"])
    print("Fair model coefficients:  ", res["fair_coefficients"])
    print("\nDI < 0.80 fails the four-fifths rule; |DPD| and |EOD| should "
          "stay within 0.10.")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
