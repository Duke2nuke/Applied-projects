"""ML model evaluation and benchmarking harness.

Compares four classifier families on the scikit-learn breast-cancer
dataset (569 real samples, 30 numeric features, binary target) with
strict train/test discipline: the scaler is fitted inside a Pipeline
on the training split only, the test split is touched once for final
metrics, and 5-fold cross-validation on the training split reports
how stable each model is before the test set is seen.

Beyond accuracy it reports precision/recall/F1, ROC-AUC, PR-AUC,
Brier score and expected calibration error (ECE), plus inference
latency, peak prediction memory, serialised model size, and a
failure-slice breakdown for the best model.

Usage:
    python3 benchmark.py                 # writes report.json + report.md
    python3 benchmark.py --seed 7 --out results/
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import tracemalloc
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_data(seed: int = 42, test_size: float = 0.25):
    """Load the dataset and make one stratified, seeded split."""
    bunch = load_breast_cancer()
    X, y = bunch.data, bunch.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return bunch, X_train, X_test, y_train, y_test


def make_models(seed: int = 42) -> dict[str, Pipeline]:
    """Four model families; scaling lives inside each pipeline.

    Tree models do not need scaling, but keeping the same pipeline
    shape for every model makes the comparison about the estimator,
    not about preprocessing differences.
    """
    return {
        "logistic_regression": Pipeline(
            [("scaler", StandardScaler()),
             ("clf", LogisticRegression(max_iter=1000, random_state=seed))]
        ),
        "random_forest": Pipeline(
            [("scaler", StandardScaler()),
             ("clf", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1))]
        ),
        "hist_gradient_boosting": Pipeline(
            [("scaler", StandardScaler()),
             ("clf", HistGradientBoostingClassifier(random_state=seed))]
        ),
        "svc_rbf": Pipeline(
            [("scaler", StandardScaler()),
             ("clf", CalibratedClassifierCV(SVC(C=1.0, gamma="scale", random_state=seed), cv=3))]
        ),
    }


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """ECE: bin predicted probabilities, compare confidence vs accuracy."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (proba > lo) & (proba <= hi) if lo > 0 else (proba >= lo) & (proba <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)


def profile_prediction(model: Pipeline, X: np.ndarray, repeats: int = 20) -> dict:
    """Median per-sample latency, peak memory and serialised size."""
    model.predict(X[:5])  # warm-up, excluded from timing
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X)
        times.append((time.perf_counter() - start) / len(X) * 1000.0)
    tracemalloc.start()
    model.predict(X)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "latency_ms_per_sample_median": round(float(np.median(times)), 4),
        "peak_predict_memory_kb": round(peak / 1024.0, 1),
        "model_size_kb": round(len(pickle.dumps(model)) / 1024.0, 1),
    }


def evaluate_model(name: str, model: Pipeline, X_train, y_train, X_test, y_test, seed: int) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    result = {
        "model": name,
        "cv_f1_mean": round(float(cv_f1.mean()), 4),
        "cv_f1_std": round(float(cv_f1.std()), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "brier": round(float(brier_score_loss(y_test, proba)), 4),
        "ece": round(expected_calibration_error(y_test, proba), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    result.update(profile_prediction(model, X_test))
    return result


def failure_slices(model: Pipeline, X_test, y_test, feature_names, feature: str = "mean radius") -> list[dict]:
    """Error rate of one model across quartiles of a single feature.

    A model can look strong on average while failing on one slice of
    the input space; this is the cheapest check that catches that.
    """
    idx = list(feature_names).index(feature)
    values = X_test[:, idx]
    pred = model.predict(X_test)
    quartiles = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    slices = []
    for i in range(4):
        lo, hi = quartiles[i], quartiles[i + 1]
        mask = (values >= lo) & (values <= hi) if i == 3 else (values >= lo) & (values < hi)
        if mask.sum() == 0:
            continue
        slices.append({
            "slice": f"{feature} Q{i + 1} [{lo:.2f}, {hi:.2f}]",
            "n": int(mask.sum()),
            "errors": int((pred[mask] != y_test[mask]).sum()),
            "error_rate": round(float((pred[mask] != y_test[mask]).mean()), 4),
        })
    return slices


def tune_logistic_c(X_train, y_train, seed: int = 42) -> dict:
    """Tune logistic regression C by cross-validation on train only.

    The test set is never used for selection; this is the honest
    version of hyperparameter tuning.
    """
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, random_state=seed))])
    search = GridSearchCV(pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    return {"best_c": search.best_params_["clf__C"],
            "cv_f1_at_best_c": round(float(search.best_score_), 4)}


def run(seed: int = 42) -> dict:
    bunch, X_train, X_test, y_train, y_test = load_data(seed)
    models = make_models(seed)
    results = [
        evaluate_model(name, model, X_train, y_train, X_test, y_test, seed)
        for name, model in models.items()
    ]
    best = max(results, key=lambda r: (r["f1"], r["roc_auc"]))
    slices = failure_slices(models[best["model"]], X_test, y_test, bunch.feature_names)
    return {
        "dataset": "sklearn breast_cancer (569 samples, 30 features, binary)",
        "seed": seed,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "results": results,
        "best_model_by_f1": best["model"],
        "logistic_c_tuning_cv_only": tune_logistic_c(X_train, y_train, seed),
        "failure_slices_best_model": slices,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# ML Benchmark Report",
        "",
        f"Dataset: {report['dataset']}  ",
        f"Seed: {report['seed']} | Train: {report['train_size']} | Test: {report['test_size']}",
        "",
        "| Model | CV F1 | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | Brier | ECE | ms/sample | Size KB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['model']} | {r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.4f} | {r['accuracy']:.4f} "
            f"| {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} "
            f"| {r['pr_auc']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} "
            f"| {r['latency_ms_per_sample_median']:.4f} | {r['model_size_kb']:.1f} |"
        )
    tuning = report.get("logistic_c_tuning_cv_only", {})
    lines += ["", f"Best by test F1: **{report['best_model_by_f1']}**", "",
              f"Logistic C tuned by train CV only: best C={tuning.get('best_c')}, "
              f"CV F1={tuning.get('cv_f1_at_best_c')} (test set not used for selection).", "",
              "## Failure slices (best model)", "",
              "| Slice | n | Errors | Error rate |", "|---|---|---|---|"]
    for s in report["failure_slices_best_model"]:
        lines.append(f"| {s['slice']} | {s['n']} | {s['errors']} | {s['error_rate']:.4f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    report = run(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    md = render_markdown(report)
    (args.out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
