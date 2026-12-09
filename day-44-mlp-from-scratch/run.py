"""Train the from-scratch MLP on the handwritten-digits dataset and report results.

Dataset: scikit-learn's bundled `load_digits` (1,797 8x8 images, 10 classes).
scikit-learn is used ONLY as a data loader and for the reference models;
all MLP training/prediction is the hand-written code in mlp.py.

Protocol (seed 42): 60% train / 20% validation (early stopping) / 20% test.
Features standardised with the training-set mean/std. Baselines: majority
class, scikit-learn LogisticRegression, and scikit-learn MLPClassifier
with the same hidden size, for an honest reference point.
"""

import json
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier as SklearnMLP

from mlp import MLPClassifier


def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std
    print(f"train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")

    model = MLPClassifier(hidden_sizes=(32,), lr=0.05, momentum=0.9,
                          l2=1e-4, batch_size=32, epochs=100,
                          patience=10, seed=42)
    t0 = time.time()
    model.fit(X_train, y_train, X_val, y_val)
    train_secs = time.time() - t0
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"from-scratch MLP (64->32->10): epochs run {model.n_epochs_run_}, "
          f"train acc {train_acc:.4f}, test acc {test_acc:.4f}, "
          f"train time {train_secs:.1f}s")
    print(f"final train loss {model.history_['train_loss'][-1]:.4f}, "
          f"best val loss {min(model.history_['val_loss']):.4f}")

    # Per-class test accuracy (honest detail: which digits it confuses).
    preds = model.predict(X_test)
    per_class = {}
    for c in range(10):
        mask = y_test == c
        per_class[str(c)] = round(float(np.mean(preds[mask] == c)), 4)
    print("per-class test accuracy:", per_class)

    # Baselines, same splits.
    majority = float(np.max(np.bincount(y_test)) / len(y_test))
    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(X_train, y_train)
    logreg_acc = float(logreg.score(X_test, y_test))
    ref = SklearnMLP(hidden_layer_sizes=(32,), max_iter=200, random_state=42,
                     early_stopping=False)
    ref.fit(X_train, y_train)
    ref_acc = float(ref.score(X_test, y_test))
    print(f"baselines: majority {majority:.4f}, logistic regression "
          f"{logreg_acc:.4f}, sklearn MLPClassifier {ref_acc:.4f}")

    results = {
        "dataset": "sklearn load_digits (1797 8x8 images, 10 classes)",
        "split": "60/20/20 train/val/test, seed 42, stratified",
        "architecture": "64 -> 32 (ReLU) -> 10 (softmax)",
        "hyperparameters": {"lr": 0.05, "momentum": 0.9, "l2": 1e-4,
                            "batch_size": 32, "epochs_max": 100,
                            "patience": 10},
        "epochs_run": model.n_epochs_run_,
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "final_train_loss": round(model.history_["train_loss"][-1], 4),
        "best_val_loss": round(min(model.history_["val_loss"]), 4),
        "train_seconds": round(train_secs, 1),
        "per_class_test_accuracy": per_class,
        "baselines": {"majority_class": round(majority, 4),
                      "logistic_regression": round(logreg_acc, 4),
                      "sklearn_mlpclassifier_32": round(ref_acc, 4)},
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    model.save("model.npz")
    print("wrote results.json and model.npz")


if __name__ == "__main__":
    main()
