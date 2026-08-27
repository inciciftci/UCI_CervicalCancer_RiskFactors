# LogReg-L2 Nested Optuna Optimization

## Experimental Context

Target: Biopsy (positive class = 1)
Primary scenario: Dx Included
Primary model: LogReg-L2 (`class_weight='balanced'`, L2 penalty, default solver)
Untuned regularization: C=0.01
Decision threshold: 0.5 (fixed — no threshold tuning)
No SMOTE/ADASYN; domain-aware fold-safe preprocessing preserved
Predictors exclude Hinselmann, Schiller, Citology (leakage columns)
Outer CV: RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42) → 25 folds
Inner CV: StratifiedKFold(n_splits=5, shuffle=True, deterministic seed per outer fold)
Optuna: TPESampler, 50 trials per outer fold, maximize mean inner PR-AUC

## Search Space

Single hyperparameter optimized:

- `C`: log-uniform [0.0001, 1000.0]

Fixed (not optimized): penalty, solver, class_weight, threshold

## Leakage-Safe Nested CV Design

For each outer fold:

1. Outer train → Optuna inner CV (preprocessing fit on inner train only)
2. Select best C by mean inner PR-AUC
3. Refit preprocessing + model on full outer train
4. Evaluate on outer validation (never used during Optuna)

Preprocessing statistics (imputation, scaling, VarianceThreshold) are learned only on the relevant training fold at every inner and outer stage.

> **Repeated CV note:** The same observation may appear in outer validation in multiple repeats. OOF predictions therefore may contain multiple rows per `Original_Row_Index` across different repeats.

## Tuned Outer-CV Performance

| Metric | Mean | Std |
| --- | --- | --- |
| PR-AUC | 0.1758 | 0.0644 |
| MCC | 0.1871 | 0.0808 |
| Recall | 0.4582 | 0.1272 |
| Specificity | 0.8345 | 0.0368 |
| ROC-AUC | 0.6546 | 0.0976 |

## Untuned vs Tuned Comparison

Paired comparison on identical outer Fold_IDs. Untuned fold records sourced from `biopsy_logreg_vs_extratrees_paired_folds.csv` where available; supplemented for Precision / Balanced Accuracy when needed.

> Repeated CV folds are not fully independent; p-values are supportive only.

| Metric | Untuned Mean | Tuned Mean | Mean Δ | Untuned Std | Tuned Std |
| --- | --- | --- | --- | --- | --- |
| PR-AUC | 0.1840 | 0.1758 | -0.0082 | 0.0682 | 0.0631 |
| MCC | 0.1705 | 0.1871 | +0.0166 | 0.0813 | 0.0792 |
| Recall | 0.4582 | 0.4582 | +0.0000 | 0.1298 | 0.1246 |
| Specificity | 0.8180 | 0.8345 | +0.0165 | 0.0298 | 0.0361 |
| Precision | 0.1491 | 0.1630 | +0.0139 | 0.0422 | 0.0442 |
| F1 | 0.2239 | 0.2386 | +0.0147 | 0.0609 | 0.0611 |
| ROC-AUC | 0.6490 | 0.6546 | +0.0056 | 0.0930 | 0.0956 |
| Balanced-Accuracy | 0.6381 | 0.6463 | +0.0082 | 0.0662 | 0.0626 |

### PR-AUC Paired Inference

Tuned − Untuned mean delta: -0.0082
Tuned wins / Untuned wins / Ties: 7 / 18 / 0
95% bootstrap CI: [-0.0157, -0.0009]
Wilcoxon p: 0.0367 | Effect size: -0.4769 (moderate)

### MCC Paired Inference

Tuned − Untuned mean delta: +0.0166
Tuned wins / Untuned wins / Ties: 16 / 9 / 0
95% bootstrap CI: [0.0028, 0.0305]
Wilcoxon p: 0.0296 | Effect size: 0.4954 (moderate)

### Recall Paired Inference

Tuned − Untuned mean delta: +0.0000
Tuned wins / Untuned wins / Ties: 15 / 10 / 0
95% bootstrap CI: [-0.0254, 0.0255]
Wilcoxon p: 0.5266 | Effect size: 0.1446 (small)

## Best C Stability

| Statistic | Best C |
| --- | --- |
| mean | 0.025373 |
| median | 0.002561 |
| std | 0.101624 |
| min | 0.000101 |
| max | 0.522236 |
| geometric_mean | 0.002507 |

### Per-Fold Best C

| Fold_ID | Repeat | Fold | Best C | Inner PR-AUC | Outer PR-AUC |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 0.004145 | 0.1977 | 0.1374 |
| 2 | 1 | 2 | 0.000116 | 0.1891 | 0.0941 |
| 3 | 1 | 3 | 0.001631 | 0.1812 | 0.2210 |
| 4 | 1 | 4 | 0.000101 | 0.2071 | 0.1648 |
| 5 | 1 | 5 | 0.004638 | 0.2428 | 0.1703 |
| 6 | 2 | 1 | 0.000803 | 0.2319 | 0.1593 |
| 7 | 2 | 2 | 0.022048 | 0.2516 | 0.1260 |
| 8 | 2 | 3 | 0.004743 | 0.2313 | 0.1931 |
| 9 | 2 | 4 | 0.006231 | 0.1468 | 0.3302 |
| 10 | 2 | 5 | 0.001188 | 0.2137 | 0.0868 |
| 11 | 3 | 1 | 0.009281 | 0.3020 | 0.0684 |
| 12 | 3 | 2 | 0.002561 | 0.1969 | 0.1570 |
| 13 | 3 | 3 | 0.522236 | 0.1652 | 0.2196 |
| 14 | 3 | 4 | 0.002230 | 0.1714 | 0.1927 |
| 15 | 3 | 5 | 0.002804 | 0.1930 | 0.1437 |
| 16 | 4 | 1 | 0.003203 | 0.1725 | 0.1030 |
| 17 | 4 | 2 | 0.001339 | 0.1693 | 0.2935 |
| 18 | 4 | 3 | 0.000573 | 0.2037 | 0.1637 |
| 19 | 4 | 4 | 0.000594 | 0.2149 | 0.1987 |
| 20 | 4 | 5 | 0.008651 | 0.2051 | 0.1668 |
| 21 | 5 | 1 | 0.001178 | 0.2059 | 0.2872 |
| 22 | 5 | 2 | 0.002025 | 0.1715 | 0.2454 |
| 23 | 5 | 3 | 0.000139 | 0.2381 | 0.1817 |
| 24 | 5 | 4 | 0.004726 | 0.2419 | 0.1383 |
| 25 | 5 | 5 | 0.027148 | 0.2476 | 0.1523 |

## Trial Summary

Total trials recorded: 1250 (1250 complete)
Trials per outer fold: 50

## Generalization Assessment

Optimization verdict (based on **outer** validation PR-AUC): **PERFORMANCE DECREASE**

- Outer PR-AUC: untuned 0.1840 → tuned 0.1758 (Δ -0.0082)
- Outer MCC delta: +0.0166
- Outer Recall delta: +0.0000

Inner Optuna best_value reflects inner-CV PR-AUC only; outer validation is the primary criterion for generalization.

## Limitations

- Repeated CV induces dependent fold observations
- Single hyperparameter (C) search; other LogReg settings fixed
- Class imbalance handled via `class_weight='balanced'` only
- Threshold fixed at 0.50
- Same patients may appear in validation across repeats

## Conclusion

1. **Did Optuna improve LogReg-L2 PR-AUC?** No meaningful outer PR-AUC gain.
2. **Was improvement visible on outer folds?** No (mean outer Δ PR-AUC = -0.0082).
3. **MCC and Recall:** MCC Δ = +0.0166; Recall Δ = +0.0000.
4. **Best C stability:** median C = 0.002561, std = 0.101624 — relatively stable.
5. **Primary model decision:** Untuned LogReg-L2 remains adequate; tuning does not materially change the primary model decision.

### Untuned Benchmark Sanity Check

Status: PASSED
