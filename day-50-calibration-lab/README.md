# Day 50 — Calibration Lab: Making a Classifier's Probabilities Honest (Day B: AI/ML Python)

A classifier can rank cases well and still lie about its confidence:
when it says "90% sure", it might be right only 60% of the time. That
gap is **miscalibration**, and it matters anywhere a probability drives
a decision — fraud review queues, medical triage, ad bidding,
abstention thresholds ("only auto-approve above 95%").

This lab builds a deliberately overconfident synthetic classifier,
then fixes its probabilities three ways, all from scratch with the
Python standard library only.

## The setup

Synthetic data, labelled as such: each case has a latent score
`z ~ N(0, 1.5)`, the label is sampled from the true risk
`sigmoid(z)`, and the model reports an inflated, noisy logit
`2.2 * z + N(0, 0.5)`. So the model is overconfident by construction,
the way deep networks and boosted trees often are in practice.
Calibrators are fitted on a 2,000-case calibration split and judged
on a separate 5,000-case test split (seed 42).

Three calibrators, implemented from scratch:

| Method | Idea | Parameters |
|---|---|---|
| Temperature scaling | `p = sigmoid(logit / T)`, T fitted by golden-section search on log-loss | 1 |
| Platt scaling | Logistic regression on the raw logit, Newton's method with a backtracking line search | 2 |
| Isotonic regression | Monotone step function of the raw probability, fitted by PAVA (pool adjacent violators) | one per block (146 here) |

Scored by expected calibration error (ECE, 10 bins), Brier score, and
log loss — plus accuracy and AUC, to show what calibration does *not*
change.

## How to run

    python3 calibration.py                  # default experiment + size sweep
    python3 calibration.py --seed 7 --n-cal 500
    python3 calibration.py --json           # full results as JSON
    python3 -m unittest -v                  # 20 tests

No dependencies. Python 3.10+.

## Results (actually run, 2026-12-15)

Test split, calibration n = 2,000, test n = 5,000, seed 42.
Fitted: temperature T = 2.254 (true inflation was 2.2), Platt
a = 0.446, b = 0.090, isotonic = 146 blocks.

| Method | ECE | Brier | Log loss | Accuracy | AUC |
|---|---|---|---|---|---|
| Raw (uncalibrated) | 0.1138 | 0.1940 | 0.6184 | 0.731 | 0.810 |
| Temperature scaling | **0.0163** | **0.1777** | **0.5275** | 0.731 | 0.810 |
| Platt scaling | 0.0225 | 0.1781 | 0.5282 | 0.731 | 0.810 |
| Isotonic regression | 0.0278 | 0.1794 | 0.5548 | 0.732 | 0.808 |

The raw model is badly overconfident at both ends: cases it scores
0.9–1.0 (mean prediction 0.969) are actually positive 85.7% of the
time, and cases it scores 0.0–0.1 (mean 0.031) are positive 15.7% of
the time. Full reliability table in `examples/report.txt`.

Three honest findings:

1. **The simplest method wins.** One-parameter temperature scaling
   beats both Platt (2 parameters) and isotonic (146 blocks) on every
   metric. The miscalibration here is a smooth logit inflation, so a
   one-parameter correction matches its shape; extra flexibility only
   fits noise in the calibration split.
2. **Calibration does not change ranking.** AUC is 0.810 before and
   after temperature/Platt (monotone transforms cannot reorder cases),
   and temperature scaling leaves accuracy at the 0.5 threshold
   exactly unchanged (it preserves the sign of the logit) while
   cutting ECE by 7x. If your metric is AUC alone, you will never
   notice miscalibration — and your thresholds will still be wrong.
3. **Isotonic needs data it does not have here.** In the size sweep
   (one shared test split, ECE): at calibration n = 100 / 500 / 2,000 /
   8,000, temperature scores 0.0121 / 0.0153 / 0.0122 / 0.0110 while
   isotonic scores 0.0346 / 0.0444 / 0.0262 / 0.0183 — improving with
   more data, as theory says, but never catching the parametric
   methods in this setup. Raw ECE on that split is 0.1231.

One real bug found by the tests during the build: undamped Newton's
method for Platt scaling diverged on a 100-case calibration split,
sending the slope to about 1.6 million (the `p(1-p)` weights collapse
and the step explodes). Fixed with a backtracking line search that
halves the step until the objective actually decreases; there is a
regression test on that exact split.

## 2-minute interview explainer

**Problem.** Accuracy and AUC measure ranking, not whether a predicted
probability means what it says. A model that is right 73% of the time
can still claim 97% confidence, which breaks any threshold, expected
-value calculation, or human-review rule built on its output.

**Approach.** I generated a synthetic classifier that is overconfident
by construction (true risk from a latent score, model logit inflated
2.2x plus noise), then implemented three standard recalibration
methods from scratch — temperature scaling, Platt scaling, isotonic
regression via PAVA — fitting each on a calibration split and scoring
on a held-out test split with ECE, Brier, and log loss.

**Results.** Raw ECE 0.114 dropped to 0.016 with temperature scaling,
which also recovered the true inflation factor (fitted T = 2.25 vs
true 2.2). Isotonic, despite being the most flexible, was worst of
the three at every calibration-set size from 100 to 8,000. AUC and
accuracy barely moved, showing calibration fixes the probabilities,
not the ranking.

**Limits.** The miscalibration is synthetic and has exactly the smooth
shape temperature scaling assumes, so its win is partly by
construction — on a model with non-monotone or subgroup-specific
miscalibration, isotonic or per-group calibration can win. ECE depends
on binning choices. Calibration is fitted on one split from the same
distribution; under distribution shift it decays and needs refitting,
which this lab does not test. Nothing here is a claim about any real
model.

## Files

- `calibration.py` — data generation, metrics, three calibrators, CLI
- `test_calibration.py` — 20 unit tests (known-value metrics, PAVA
  example, parameter recovery, divergence regression, CLI)
- `examples/report.txt`, `examples/results.json` — default run output
- `requirements.txt` — no dependencies, standard library only
- `LICENSE` — MIT
