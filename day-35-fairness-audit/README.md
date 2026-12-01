# Day 35 — fairness-audit: Bias Audit for a Binary Classifier (Day B: AI/ML Python)

A from-scratch logistic-regression hiring-screening model on **synthetic**
applicant data, audited for group fairness — the kind of check a team
should run before any screening model ships, and the kind of thing that
gets asked about in responsible-AI interviews.

## The problem

Historical hiring decisions are biased. Train a model on them and it
learns the bias — especially through a **proxy feature** that correlates
with the protected group but has nothing to do with qualification. This
tool shows the bias, measures it with standard fairness metrics, and
compares two fixes.

## What it does

1. Generates 4,000 **fictional** applicants (seed 42): skill, experience,
   education, interview scores, a protected group (0/1), and
   `network_score` — a proxy that averages 0.65 for group 1 vs 0.35 for
   group 0 and is unrelated to qualification.
2. Two label sets: `y_true` (true qualification — same ~41% rate in both
   groups) and `y_hist` (historical decisions — 35% of qualified group-0
   applicants were historically rejected, so group 0's training positive
   rate is 27.7% vs 41.8% for group 1). Models train on `y_hist` and are
   audited against `y_true` — the standard fairness-audit setup.
3. Trains three variants of a numpy logistic regression (gradient
   descent, L2, from scratch) and audits each on 1,000 held-out
   applicants: accuracy, selection rate per group, demographic parity
   difference (DPD), disparate impact ratio (DI, four-fifths rule),
   equal opportunity difference (EOD, true-positive-rate gap), accuracy
   gap. Verdict PASS needs DI ≥ 0.80 and |DPD|, |EOD| ≤ 0.10.

## Measured results (run 30 Nov 2026, seed 42, test n=1,000)

| variant | acc | sel. group 0 | sel. group 1 | DPD | DI | EOD | verdict |
|---------|----:|---:|---:|---:|---:|---:|:---:|
| biased (uses proxy) | 0.690 | 0.150 | 0.303 | +0.153 | **0.495** | +0.238 | **FAIL** |
| fair (proxy dropped) | 0.689 | 0.195 | 0.216 | +0.020 | 0.906 | +0.055 | PASS |
| threshold-adjusted | 0.690 | 0.193 | 0.216 | +0.022 | 0.896 | +0.055 | PASS |

The biased model selects group-1 applicants at twice the rate of group-0
applicants (0.303 vs 0.150) even though both groups are truly qualified
at the same ~41% rate — and its `network_score` coefficient (+0.261) is
the fingerprint: the model learned to use the proxy to reproduce the
historical bias. Dropping the proxy fixes it almost completely (DI 0.495
→ 0.906) at **no accuracy cost** (0.690 → 0.689). Per-group threshold
adjustment was barely needed here (thresholds 0.501 vs 0.499) because
removing the proxy already restored parity — itself a finding: fix the
inputs before reaching for post-processing.

Accuracy context: all three models score ~0.69 against true labels,
vs 0.591 for a reject-everyone baseline. The modest accuracy is honest:
labels are probabilistic and the models train on biased historical
labels, not on ground truth. The audit is about the *gap between
groups*, not about squeezing accuracy.

## How to run

```bash
pip install -r requirements.txt   # numpy only
python fairness_audit.py          # prints the table, writes results.json
python fairness_audit.py --n 10000 --seed 7 --out results.json
python -m unittest test_fairness_audit -v   # 16 tests
```

## 2-minute interview explainer

**Problem:** a screening model trained on historical hiring decisions
inherits their bias, and the bias often travels through a proxy feature
rather than the protected attribute itself — so "we never feed it gender"
is not a defence. **Approach:** I generated synthetic applicants where
qualification is identical across groups but historical labels reject
35% of qualified group-0 applicants, then trained a from-scratch
logistic regression three ways — with the proxy, without it, and with
per-group thresholds — and scored each on demographic parity, disparate
impact, and equal opportunity against true qualification.
**Results:** the proxy model fails the four-fifths rule (DI 0.495,
group 1 selected twice as often) while the no-proxy model passes
(DI 0.906) with the same accuracy, 0.689 vs 0.690. **Limits:** the data
is synthetic and the groups are binary; real audits need real labels,
intersectional groups, and a decision about which fairness definition
applies — demographic parity, equal opportunity and calibration cannot
all hold at once, so the metric choice is itself a policy decision, not
a maths one.

## Limits (read before reusing)

- All data is **synthetic and fictional** — no real applicants, no real
  hiring decisions, no conclusion about any real group.
- Binary protected attribute only; real fairness work is intersectional
  (group × other attributes) and needs much larger samples per cell.
- The PASS/FAIL thresholds (DI ≥ 0.80, gaps ≤ 0.10) are audit
  conventions, not law — the numbers are the finding, the label is a
  shorthand.
- Dropping a proxy only works when the remaining features are not
  themselves proxies; in real data you have to check that too.
- Threshold adjustment equalises selection rates but can lower
  accuracy and is not always legal or appropriate — it is shown here
  as a technique, not a recommendation.

## Files

- `fairness_audit.py` — data generation, logistic regression, metrics,
  CLI (`--n`, `--seed`, `--out`)
- `test_fairness_audit.py` — 16 tests (metrics hand-checked, data
  invariants, end-to-end bias/fix behaviour, CLI)
- `results.json` — full output of the run above
- `requirements.txt` — numpy only
