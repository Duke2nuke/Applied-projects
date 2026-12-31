# ML Benchmark Harness — Model Evaluation Beyond Accuracy

A reproducible Python harness that compares four classifier families
on a real dataset and reports the things an accuracy number hides:
ranking quality, probability calibration, cross-validation stability,
inference latency, model size, and where the best model still fails.

Built as JD-matched proof for ML engineering / model evaluation work:
training and inference pipelines, evaluation frameworks, numerical
workflows, and performance trade-offs. It is a deliberate upgrade on
the earlier single-model projects in this repo (Day 20 churn, Day 50
calibration-lab): here calibration is one column in a full model
comparison, not the whole project.

## Problem

Picking a model by test accuracy alone is how teams ship a model that
is slow, huge, badly calibrated, or quietly failing on one slice of
the input space. This harness makes those trade-offs visible in one
rerunnable report.

## Approach

- **Data**: scikit-learn breast-cancer dataset, 569 real samples,
  30 numeric features, binary target. No download needed.
- **Discipline**: one stratified split (426 train / 143 test, seed
  42). The scaler is fitted inside a `Pipeline` on the training
  split only, so test statistics never leak into preprocessing.
  5-fold cross-validation on the training split reports stability
  before the test set is touched.
- **Models**: logistic regression, random forest (300 trees),
  histogram gradient boosting, and RBF SVC wrapped in
  `CalibratedClassifierCV` so its probabilities are honest.
  Default-ish hyperparameters on purpose: this compares model
  families, it is not a tuning exercise.
- **Metrics**: accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
  Brier score, expected calibration error (10 bins), confusion
  counts, median per-sample latency over 20 repeats, peak prediction
  memory (`tracemalloc`), serialised model size.
- **Failure slices**: error rate of the best model across quartiles
  of `mean radius`, because an average can hide a bad region.

## How to run

```bash
pip install -r requirements.txt
python3 benchmark.py              # writes report.json + report.md
python3 benchmark.py --seed 7 --out results/
python3 -m unittest -v            # 7 tests
```

## Measured results (actual run, 31 Dec 2026, seed 42)

| Model | CV F1 | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | Brier | ECE | ms/sample | Size KB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.9833±0.0070 | 0.9860 | 0.9889 | 0.9889 | 0.9889 | 0.9977 | 0.9986 | 0.0181 | 0.0310 | 0.0021 | 2.0 |
| random_forest | 0.9665±0.0139 | 0.9580 | 0.9565 | 0.9778 | 0.9670 | 0.9949 | 0.9970 | 0.0296 | 0.0481 | 0.3261 | 1307.0 |
| hist_gradient_boosting | 0.9740±0.0090 | 0.9720 | 0.9674 | 0.9889 | 0.9780 | 0.9931 | 0.9957 | 0.0250 | 0.0326 | 0.0108 | 265.3 |
| svc_rbf | 0.9758±0.0045 | 0.9790 | 0.9888 | 0.9778 | 0.9832 | 0.9964 | 0.9978 | 0.0242 | 0.0472 | 0.0359 | 64.1 |

Logistic regression C was also tuned by cross-validation on the
training split only (grid 0.01 to 100): best C=1.0, CV F1 0.9833.
The test set was not used for selection, and the default was already
optimal, which is itself a useful negative result.

Failure slices, best model (logistic regression): both of its 2 test
errors fall in the third `mean radius` quartile (error rate 0.0556,
n=36); the other three quartiles are error-free on this split.

**Reading**: the simplest model wins here. Logistic regression has
the best CV F1, best test F1, best ROC-AUC and lowest Brier score,
while being about 650x smaller than the random forest (2.0 KB vs
1307 KB) and roughly two orders of magnitude faster per sample.
Latency numbers are machine-dependent; the ranking, not the absolute
value, is the point. On a near-linearly-separable dataset, model
complexity bought nothing — and the harness is what makes that
visible instead of assumed.

## Limitations (honest)

- One dataset, and an easy, well-studied one. These scores say the
  harness works; they are not a claim about clinical performance,
  and nothing here is a medical tool.
- Only logistic C is tuned (by train CV). Tuning every model family
  the same way is the obvious next step before claiming a winner.
- Single test split (143 samples), so small metric differences are
  within noise. CV mean±std is reported for exactly this reason.
- Slice analysis uses one feature's quartiles. Real failure analysis
  needs domain slices and more data per slice.
- Latency is measured on one machine with warm caches; production
  serving numbers would differ.

## 2-minute interview explainer

"I built a benchmark harness that compares four model families —
logistic regression, random forest, gradient boosting and an RBF
SVC — on the breast-cancer dataset, with the scaler inside a
pipeline so nothing leaks from the test set. I report cross-validated
F1 for stability, then test precision, recall, ROC-AUC, PR-AUC,
Brier and calibration error, plus latency, memory and model size,
because accuracy alone hides trade-offs. The interesting result is
that logistic regression won on almost everything: F1 0.989, ROC-AUC
0.998, and it is 2 KB against the random forest's 1.3 MB, so the
complex model bought nothing on this data. I also slice the best
model's errors by feature quartile; both errors sat in one quartile,
which is the kind of thing an average hides. Limits: one easy
dataset, only logistic C tuned, single test split, so I treat small differences
as noise and lean on the CV numbers."
