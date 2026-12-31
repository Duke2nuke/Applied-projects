# ML Benchmark Report

Dataset: sklearn breast_cancer (569 samples, 30 features, binary)  
Seed: 42 | Train: 426 | Test: 143

| Model | CV F1 | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | Brier | ECE | ms/sample | Size KB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.9833±0.0070 | 0.9860 | 0.9889 | 0.9889 | 0.9889 | 0.9977 | 0.9986 | 0.0181 | 0.0310 | 0.0021 | 2.0 |
| random_forest | 0.9665±0.0139 | 0.9580 | 0.9565 | 0.9778 | 0.9670 | 0.9949 | 0.9970 | 0.0296 | 0.0481 | 0.3261 | 1307.0 |
| hist_gradient_boosting | 0.9740±0.0090 | 0.9720 | 0.9674 | 0.9889 | 0.9780 | 0.9931 | 0.9957 | 0.0250 | 0.0326 | 0.0108 | 265.3 |
| svc_rbf | 0.9758±0.0045 | 0.9790 | 0.9888 | 0.9778 | 0.9832 | 0.9964 | 0.9978 | 0.0242 | 0.0472 | 0.0359 | 64.1 |

Best by test F1: **logistic_regression**

Logistic C tuned by train CV only: best C=1.0, CV F1=0.9833 (test set not used for selection).

## Failure slices (best model)

| Slice | n | Errors | Error rate |
|---|---|---|---|
| mean radius Q1 [7.76, 11.89] | 35 | 0 | 0.0000 |
| mean radius Q2 [11.89, 13.59] | 36 | 0 | 0.0000 |
| mean radius Q3 [13.59, 16.13] | 36 | 2 | 0.0556 |
| mean radius Q4 [16.13, 27.42] | 36 | 0 | 0.0000 |
