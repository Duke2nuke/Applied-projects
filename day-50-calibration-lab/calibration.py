#!/usr/bin/env python3
"""Day 50 - Calibration Lab (Day B: AI/ML Python).

A classifier can rank well and still lie about its confidence: when it
says "90% sure", it might be right only 60% of the time. That gap is
miscalibration, and it matters anywhere a probability drives a decision
(fraud review queues, medical triage, bidding, abstention thresholds).

This lab builds a deliberately overconfident synthetic classifier, then
fixes its probabilities three ways, all implemented from scratch with
the standard library only:

  * temperature scaling - one parameter T, p = sigmoid(logit / T)
  * Platt scaling       - logistic regression on the raw logit
  * isotonic regression - monotone step function fitted by PAVA
                          (pool adjacent violators algorithm)

Calibrators are fitted on a calibration split and judged on a separate
test split by expected calibration error (ECE), Brier score, and log
loss. Accuracy and AUC are reported too, to show what calibration does
and does not change: monotone recalibration cannot change the ranking,
so AUC stays put while the probabilities become honest.

The data is synthetic and labelled as such. Nothing here is a claim
about any real model.

Usage:
    python calibration.py
    python calibration.py --seed 7 --n-cal 500 --n-test 5000
    python calibration.py --json
"""

import argparse
import json
import math
import random
import sys

EPS = 1e-12


# ---------------------------------------------------------------- basics

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------- metrics

def ece(probs, labels, n_bins=10):
    """Expected calibration error: bin by predicted probability, compare
    mean prediction vs observed frequency, weight by bin size."""
    bins = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((p, y))
    total = len(probs)
    err = 0.0
    for b in bins:
        if not b:
            continue
        mean_p = sum(p for p, _ in b) / len(b)
        freq = sum(y for _, y in b) / len(b)
        err += (len(b) / total) * abs(mean_p - freq)
    return err


def reliability_table(probs, labels, n_bins=10):
    rows = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        members = [(p, y) for p, y in zip(probs, labels)
                   if lo <= p < hi or (i == n_bins - 1 and p == 1.0)]
        if members:
            rows.append({
                "bin": [round(lo, 2), round(hi, 2)],
                "count": len(members),
                "mean_predicted": sum(p for p, _ in members) / len(members),
                "observed_frequency": sum(y for _, y in members) / len(members),
            })
        else:
            rows.append({"bin": [round(lo, 2), round(hi, 2)], "count": 0,
                         "mean_predicted": None, "observed_frequency": None})
    return rows


def brier(probs, labels):
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs)


def log_loss(probs, labels):
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, EPS), 1.0 - EPS)
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(probs)


def accuracy(probs, labels, threshold=0.5):
    correct = sum(1 for p, y in zip(probs, labels)
                  if (p >= threshold) == (y == 1))
    return correct / len(probs)


def auc(probs, labels):
    """Rank-based AUC (Mann-Whitney), ties count as half a win."""
    order = sorted(range(len(probs)), key=lambda i: probs[i])
    ranks = [0.0] * len(probs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and probs[order[j + 1]] == probs[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based ranks
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def score(probs, labels):
    return {
        "ece": ece(probs, labels),
        "brier": brier(probs, labels),
        "log_loss": log_loss(probs, labels),
        "accuracy": accuracy(probs, labels),
        "auc": auc(probs, labels),
    }


# ---------------------------------------------------------------- calibrators

def fit_temperature(logits, labels):
    """Find T > 0 minimising NLL of sigmoid(logit / T).

    Golden-section search over log(T) in [-3, 3]. NLL is convex in
    1/T, so a unimodal search over log T is safe here.
    """
    def nll(log_t):
        t = math.exp(log_t)
        return log_loss([sigmoid(z / t) for z in logits], labels)

    lo, hi = -3.0, 3.0
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    for _ in range(80):
        if nll(c) < nll(d):
            hi, d = d, c
            c = hi - inv_phi * (hi - lo)
        else:
            lo, c = c, d
            d = lo + inv_phi * (hi - lo)
    return math.exp((lo + hi) / 2.0)


def fit_platt(logits, labels, l2=1e-4, iterations=100):
    """Logistic regression p = sigmoid(a * logit + b) by Newton's method
    (2 parameters, so the Hessian inverse is written out directly)."""
    def objective(aa, bb):
        nll = log_loss([sigmoid(aa * z + bb) for z in logits], labels)
        return nll * len(logits) + 0.5 * l2 * aa * aa

    a, b = 1.0, 0.0
    for _ in range(iterations):
        g_a = g_b = h_aa = h_ab = h_bb = 0.0
        for z, y in zip(logits, labels):
            p = sigmoid(a * z + b)
            r = p - y
            w = max(p * (1.0 - p), EPS)
            g_a += r * z
            g_b += r
            h_aa += w * z * z
            h_ab += w * z
            h_bb += w
        g_a += l2 * a
        h_aa += l2
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < EPS:
            break
        step_a = (h_bb * g_a - h_ab * g_b) / det
        step_b = (h_aa * g_b - h_ab * g_a) / det
        # Backtracking line search: a full Newton step can overshoot
        # badly when the calibration set is small and the weights
        # p(1-p) collapse, sending a and b to absurd values. Halve
        # the step until the objective actually decreases.
        current = objective(a, b)
        scale = 1.0
        while scale > 1e-9 and objective(a - scale * step_a,
                                          b - scale * step_b) > current:
            scale /= 2.0
        a -= scale * step_a
        b -= scale * step_b
        if abs(scale * step_a) < 1e-10 and abs(scale * step_b) < 1e-10:
            break
    return a, b


def fit_isotonic(probs, labels):
    """Isotonic regression by PAVA. Returns (block_upper_edges, values):
    a non-decreasing step function of the raw probability."""
    pairs = sorted(zip(probs, labels))
    # Each block: [sum of labels, count, max prob in block]
    blocks = []
    for p, y in pairs:
        blocks.append([float(y), 1, p])
        while (len(blocks) >= 2
               and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]):
            top = blocks.pop()
            prev = blocks.pop()
            blocks.append([prev[0] + top[0], prev[1] + top[1], top[2]])
    edges = [b[2] for b in blocks]
    values = [b[0] / b[1] for b in blocks]
    return edges, values


def apply_isotonic(model, probs):
    edges, values = model
    out = []
    for p in probs:
        # First block whose upper edge is >= p; past the end, last value.
        lo, hi = 0, len(edges) - 1
        idx = len(edges) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if edges[mid] >= p:
                idx = mid
                hi = mid - 1
            else:
                lo = mid + 1
        out.append(min(max(values[idx], EPS), 1.0 - EPS))
    return out


# ---------------------------------------------------------------- synthetic data

def make_split(rng, n, overconfidence, noise):
    """True risk from a latent score; the model reports an inflated,
    noisy version of the true logit, so it is overconfident by design."""
    logits, labels = [], []
    for _ in range(n):
        z_true = rng.gauss(0.0, 1.5)
        y = 1 if rng.random() < sigmoid(z_true) else 0
        z_model = overconfidence * z_true + rng.gauss(0.0, noise)
        logits.append(z_model)
        labels.append(y)
    return logits, labels


def run_experiment(seed=42, n_cal=2000, n_test=5000,
                   overconfidence=2.2, noise=0.5):
    rng = random.Random(seed)
    cal_logits, cal_labels = make_split(rng, n_cal, overconfidence, noise)
    test_logits, test_labels = make_split(rng, n_test, overconfidence, noise)

    raw_test = [sigmoid(z) for z in test_logits]

    temperature = fit_temperature(cal_logits, cal_labels)
    temp_test = [sigmoid(z / temperature) for z in test_logits]

    a, b = fit_platt(cal_logits, cal_labels)
    platt_test = [sigmoid(a * z + b) for z in test_logits]

    iso_model = fit_isotonic([sigmoid(z) for z in cal_logits], cal_labels)
    iso_test = apply_isotonic(iso_model, raw_test)

    methods = {
        "raw (uncalibrated)": raw_test,
        "temperature scaling": temp_test,
        "platt scaling": platt_test,
        "isotonic regression": iso_test,
    }
    return {
        "setup": {
            "seed": seed, "n_calibration": n_cal, "n_test": n_test,
            "overconfidence_factor": overconfidence, "logit_noise_sd": noise,
            "data": "synthetic - latent Gaussian score, labels sampled "
                    "from the true sigmoid risk, model logit inflated",
        },
        "fitted": {
            "temperature": temperature,
            "platt_a": a, "platt_b": b,
            "isotonic_blocks": len(iso_model[0]),
        },
        "test_metrics": {name: score(p, test_labels)
                         for name, p in methods.items()},
        "reliability_raw": reliability_table(raw_test, test_labels),
        "reliability_temperature": reliability_table(temp_test, test_labels),
    }


def calibration_size_sweep(seed=42, sizes=(100, 500, 2000, 8000),
                           n_test=5000, overconfidence=2.2, noise=0.5):
    """How much calibration data does each method need? Isotonic has a
    free parameter per block, so it should suffer most when data is thin.
    Every size is judged on the SAME fixed test split; only the
    calibration split changes."""
    test_logits, test_labels = make_split(random.Random(seed + 10000),
                                          n_test, overconfidence, noise)
    raw_test = [sigmoid(z) for z in test_logits]
    rows = []
    for n_cal in sizes:
        cal_logits, cal_labels = make_split(random.Random(seed + n_cal),
                                            n_cal, overconfidence, noise)
        temperature = fit_temperature(cal_logits, cal_labels)
        a, b = fit_platt(cal_logits, cal_labels)
        iso_model = fit_isotonic([sigmoid(z) for z in cal_logits],
                                 cal_labels)
        methods = {
            "raw (uncalibrated)": raw_test,
            "temperature scaling": [sigmoid(z / temperature)
                                    for z in test_logits],
            "platt scaling": [sigmoid(a * z + b) for z in test_logits],
            "isotonic regression": apply_isotonic(iso_model, raw_test),
        }
        rows.append({
            "n_calibration": n_cal,
            "ece": {name: ece(p, test_labels)
                    for name, p in methods.items()},
        })
    return rows


# ---------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare probability calibration methods on a "
                    "synthetic overconfident classifier.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cal", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=5000)
    parser.add_argument("--overconfidence", type=float, default=2.2,
                        help="factor inflating the model's logit (default 2.2)")
    parser.add_argument("--noise", type=float, default=0.5,
                        help="sd of noise added to the model logit (default 0.5)")
    parser.add_argument("--json", action="store_true",
                        help="print the full result as JSON")
    args = parser.parse_args(argv)
    if args.n_cal < 20 or args.n_test < 20:
        parser.error("--n-cal and --n-test must be at least 20")

    result = run_experiment(seed=args.seed, n_cal=args.n_cal,
                            n_test=args.n_test,
                            overconfidence=args.overconfidence,
                            noise=args.noise)
    sweep = calibration_size_sweep(seed=args.seed, n_test=args.n_test,
                                   overconfidence=args.overconfidence,
                                   noise=args.noise)

    if args.json:
        print(json.dumps({"experiment": result, "size_sweep": sweep},
                         indent=2))
        return 0

    s, f = result["setup"], result["fitted"]
    print("Calibration Lab - synthetic overconfident classifier")
    print(f"seed={s['seed']}  calibration n={s['n_calibration']}  "
          f"test n={s['n_test']}  logit inflation x{s['overconfidence_factor']}"
          f"  noise sd={s['logit_noise_sd']}")
    print(f"fitted: temperature T={f['temperature']:.3f}  "
          f"Platt a={f['platt_a']:.3f} b={f['platt_b']:.3f}  "
          f"isotonic blocks={f['isotonic_blocks']}")
    print()
    print(f"{'method':<22} {'ECE':>7} {'Brier':>7} {'logloss':>8} "
          f"{'acc':>6} {'AUC':>6}")
    for name, m in result["test_metrics"].items():
        print(f"{name:<22} {m['ece']:>7.4f} {m['brier']:>7.4f} "
              f"{m['log_loss']:>8.4f} {m['accuracy']:>6.3f} {m['auc']:>6.3f}")
    print()
    print("Reliability (raw): predicted vs observed, test split")
    for row in result["reliability_raw"]:
        if row["count"]:
            print(f"  bin {row['bin'][0]:.1f}-{row['bin'][1]:.1f}  "
                  f"n={row['count']:>5}  predicted "
                  f"{row['mean_predicted']:.3f}  observed "
                  f"{row['observed_frequency']:.3f}")
    print()
    print("ECE vs calibration-set size (one shared test split):")
    names = list(sweep[0]["ece"].keys())
    print(f"{'n_cal':>7} " + " ".join(f"{n.split()[0]:>12}" for n in names))
    for row in sweep:
        print(f"{row['n_calibration']:>7} " +
              " ".join(f"{row['ece'][n]:>12.4f}" for n in names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
