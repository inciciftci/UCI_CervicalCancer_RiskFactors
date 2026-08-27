# FLAML AutoML Challenger Experiment

## Experimental Context

Target: Biopsy (positive class = 1)
Primary scenario: Dx Included
Primary model remains: Untuned LogReg-L2 (C=0.01) — FLAML is a challenger only
Decision threshold: 0.5 (fixed — no threshold tuning)
No SMOTE/ADASYN; domain-aware fold-safe preprocessing preserved
Predictors exclude Hinselmann, Schiller, Citology (leakage columns)
Outer CV: RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42) → 25 folds
Inner CV (FLAML): 5-fold stratified with preprocessing fit on inner train only
FLAML time budget: 300 sec per outer fold
Mode: production (5×5)
Estimator families: lgbm, xgboost, rf, extra_tree

## Leakage-Safe Methodology

FLAML's built-in preprocessing is **not** used. Instead:

1. Outer train raw DataFrame is passed to FLAML as row-index features
2. Custom fold-safe FLAML estimators apply `CervicalPreprocessor` inside each inner-CV training split (`fit` on inner train only; `predict_proba` transforms inner val)
3. FLAML selects model/hyperparameters using mean inner PR-AUC (custom metric: 1 − AP)
4. Best config is refit on full outer train with fold-safe preprocessing
5. Final metrics computed on outer validation (never seen during search)

> **Repeated CV note:** The same observation may appear in outer validation in multiple repeats. OOF predictions may contain multiple rows per `Original_Row_Index`.

> **Statistical note:** Repeated CV folds are not fully independent; Wilcoxon p-values are supportive only, not definitive proof.

## FLAML Outer-CV Performance

| Metric | Mean | Std |
| --- | --- | --- |
| PR-AUC | 0.1319 | 0.0481 |
| MCC | 0.0860 | 0.1025 |
| Recall | 0.2655 | 0.2014 |
| Specificity | 0.8555 | 0.1580 |
| ROC-AUC | 0.6136 | 0.0907 |

## Model Selection Frequency

| Estimator | N Selected | Selection Rate | Mean Outer PR-AUC |
| --- | --- | --- | --- |
| extra_tree | 8 | 0.3200 | 0.1441 |
| rf | 7 | 0.2800 | 0.1425 |
| lgbm | 6 | 0.2400 | 0.1020 |
| xgboost | 4 | 0.1600 | 0.1338 |

> **Instability note:** No single estimator family was selected in ≥50% of outer folds.

## Comparison Summary (Untuned LogReg vs Optuna vs FLAML)

| Model | PR-AUC | MCC | Recall | Specificity | Precision | F1 | ROC-AUC | Balanced-Accuracy | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Untuned LogReg-L2 | 0.1840 | 0.1705 | 0.4582 | 0.8180 | 0.1491 | 0.2239 | 0.6490 | 0.6381 | — |
| Optuna LogReg-L2 (reference) | 0.1758 | 0.1871 | 0.4582 | 0.8345 | 0.1630 | 0.2386 | 0.6546 | 0.6463 | — |
| FLAML Challenger | 0.1319 | 0.0860 | 0.2655 | 0.8555 | 0.1187 | 0.1506 | 0.6136 | 0.5605 | — |

## Paired FLAML vs Untuned LogReg (identical Fold_IDs)

| Metric | LogReg Mean | FLAML Mean | Mean Δ | FLAML Wins | LogReg Wins |
| --- | --- | --- | --- | --- | --- |
| PR-AUC | 0.1840 | 0.1319 | -0.0521 | 7 | 18 |
| MCC | 0.1705 | 0.0860 | -0.0845 | 5 | 20 |
| Recall | 0.4582 | 0.2655 | -0.1927 | 5 | 20 |
| Specificity | 0.8180 | 0.8555 | +0.0375 | 21 | 4 |
| Precision | 0.1491 | 0.1187 | -0.0305 | 8 | 16 |
| F1 | 0.2239 | 0.1506 | -0.0733 | 3 | 22 |
| ROC-AUC | 0.6490 | 0.6136 | -0.0355 | 9 | 16 |
| Balanced-Accuracy | 0.6381 | 0.5605 | -0.0776 | 4 | 21 |

### PR-AUC Paired Inference

FLAML − LogReg mean delta: -0.0521
Median delta: -0.0620
FLAML wins / LogReg wins / Ties: 7 / 18 / 0
95% bootstrap CI: [-0.0821, -0.0225]
Wilcoxon p: 0.0025 | Effect size: -0.6677 (large)

### MCC Paired Inference

FLAML − LogReg mean delta: -0.0845
Median delta: -0.0664
FLAML wins / LogReg wins / Ties: 5 / 20 / 0
95% bootstrap CI: [-0.1262, -0.0429]
Wilcoxon p: 0.0008 | Effect size: -0.7292 (large)

### Recall Paired Inference

FLAML − LogReg mean delta: -0.1927
Median delta: -0.1818
FLAML wins / LogReg wins / Ties: 5 / 20 / 0
95% bootstrap CI: [-0.2691, -0.1163]
Wilcoxon p: 0.0009 | Effect size: -0.7569 (large)

## Class Imbalance Handling

No SMOTE, ADASYN, or random oversampling.
Tree/boosting models may optimize `scale_pos_weight` / `class_weight` via FLAML search space (fold-specific ratio from inner train).

## Success Criteria

**AutoML verdict (outer PR-AUC): PERFORMANCE DECREASE**

Primary question: Does FLAML improve unseen outer-fold PR-AUC vs LogReg-L2?
Internal FLAML best score is **not** the final performance criterion.

## Primary Model Decision

FLAML does **not** automatically replace LogReg-L2 as primary model.
Re-evaluation requires: higher outer PR-AUC, reasonable stability, acceptable secondary metrics, and verified leakage safety.

### Untuned LogReg Benchmark Sanity Check

Status: PASSED
