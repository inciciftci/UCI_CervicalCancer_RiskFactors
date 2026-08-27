# LogReg-L2 vs ExtraTrees — Paired CV Comparison

## Experimental Setup

Target: Biopsy
Primary scenario: Dx Included
Outer CV: 5x5 RepeatedStratifiedKFold
Decision threshold: 0.50

Models:
- LogReg-L2
- ExtraTrees

## Mean Performance

| Metric | LogReg-L2 | ExtraTrees | Delta |
| --- | --- | --- | --- |
| PR_AUC | 0.1843 | 0.1793 | +0.0050 |
| MCC | 0.1704 | 0.1895 | -0.0191 |
| Recall | 0.4582 | 0.3855 | +0.0727 |
| Specificity | 0.8182 | 0.8799 | -0.0617 |
| F1 | 0.2236 | 0.2451 | -0.0215 |
| ROC_AUC | 0.6509 | 0.6655 | -0.0146 |

## Fold-Level Paired Differences

_25 outer folds; Delta = LogReg-L2 − ExtraTrees._

| Repeat | Fold | Fold_ID | Δ PR-AUC | Δ MCC | Δ Recall | Δ Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | -0.0056 | -0.0749 | +0.0000 | -0.0621 |
| 1 | 2 | 2 | -0.0213 | -0.0236 | +0.0909 | -0.0938 |
| 1 | 3 | 3 | +0.0546 | -0.0113 | +0.0909 | -0.0625 |
| 1 | 4 | 4 | +0.0628 | -0.1339 | -0.0909 | -0.0750 |
| 1 | 5 | 5 | +0.0086 | -0.0212 | +0.0909 | -0.0688 |
| 2 | 1 | 6 | -0.0038 | -0.0652 | +0.0000 | -0.0621 |
| 2 | 2 | 7 | -0.0849 | -0.0100 | +0.0909 | -0.0750 |
| 2 | 3 | 8 | +0.0566 | +0.0441 | +0.1818 | -0.0500 |
| 2 | 4 | 9 | -0.0219 | -0.0911 | +0.0000 | -0.0625 |
| 2 | 5 | 10 | -0.0182 | +0.0590 | +0.1818 | -0.0625 |
| 3 | 1 | 11 | -0.0002 | -0.0270 | +0.0000 | -0.0373 |
| 3 | 2 | 12 | +0.0497 | -0.0116 | +0.0909 | -0.0687 |
| 3 | 3 | 13 | +0.1006 | -0.0719 | +0.0000 | -0.0687 |
| 3 | 4 | 14 | -0.1257 | -0.1075 | +0.0000 | -0.0938 |
| 3 | 5 | 15 | +0.0014 | +0.0125 | +0.0909 | -0.0375 |
| 4 | 1 | 16 | -0.0442 | -0.0869 | -0.0909 | -0.0373 |
| 4 | 2 | 17 | +0.0973 | -0.0665 | +0.0000 | -0.0625 |
| 4 | 3 | 18 | +0.0152 | +0.1890 | +0.4545 | -0.1000 |
| 4 | 4 | 19 | +0.0281 | +0.0360 | +0.1818 | -0.0563 |
| 4 | 5 | 20 | -0.1323 | -0.0509 | +0.0000 | -0.0500 |
| 5 | 1 | 21 | +0.0672 | -0.0808 | +0.0000 | -0.0683 |
| 5 | 2 | 22 | +0.0616 | -0.1103 | -0.0909 | -0.0625 |
| 5 | 3 | 23 | +0.0027 | +0.0678 | +0.1818 | -0.0375 |
| 5 | 4 | 24 | +0.0264 | +0.1793 | +0.2727 | -0.0062 |
| 5 | 5 | 25 | -0.0500 | -0.0214 | +0.0909 | -0.0812 |

## PR-AUC Comparison

Mean difference: +0.0050
95% bootstrap CI: [-0.0192, 0.0272]
Wilcoxon statistic: 135.0000
Wilcoxon p-value: 0.4742
Effect size (rank-biserial): 0.1692 (small)
LogReg fold wins: 14/25
ExtraTrees fold wins: 11/25
Ties: 0

## MCC Comparison

Mean difference: -0.0191
95% bootstrap CI: [-0.0483, 0.0130]
Wilcoxon statistic: 99.0000
Wilcoxon p-value: 0.0903
Effect size (rank-biserial): -0.3908 (moderate)
LogReg fold wins: 7/25
ExtraTrees fold wins: 18/25
Ties: 0

## Recall–Specificity Trade-off

| | LogReg-L2 | ExtraTrees | Delta |
| --- | --- | --- | --- |
| Recall | 0.4582 | 0.3855 | +0.0727 |
| Specificity | 0.8182 | 0.8799 | -0.0617 |

## Methodological Limitation

> Fold-level observations from repeated cross-validation are not fully independent because training sets overlap. Therefore, paired significance tests are treated as supportive rather than definitive evidence.

Repeated CV folds are not fully statistically independent because training sets overlap.
Statistical tests are interpreted as supporting evidence only.

## Benchmark Sanity Check

Status: FAILED

| Model | Metric | Expected | Computed | Deviation |
| --- | --- | --- | --- | --- |
| LogReg-L2 | PR_AUC | 0.1840 | 0.1843 | +0.0003 |
| LogReg-L2 | MCC | 0.1705 | 0.1704 | -0.0001 |
| LogReg-L2 | Recall | 0.4582 | 0.4582 | -0.0000 |
| LogReg-L2 | Specificity | 0.8180 | 0.8182 | +0.0002 |
| LogReg-L2 | F1 | 0.2239 | 0.2236 | -0.0003 |
| ExtraTrees | PR_AUC | 0.1835 | 0.1793 | -0.0042 |
| ExtraTrees | MCC | 0.1778 | 0.1895 | +0.0117 |
| ExtraTrees | Recall | 0.3673 | 0.3855 | +0.0182 |
| ExtraTrees | Specificity | 0.8802 | 0.8799 | -0.0003 |
| ExtraTrees | F1 | 0.2352 | 0.2451 | +0.0099 |

## Decision Support

Objective metric comparison only.
Do not automatically declare a final model.

Consider:
- PR-AUC advantage
- MCC advantage
- Recall advantage
- Specificity advantage
- F1 advantage
- Fold-win counts
- Bootstrap confidence intervals
- Effect size
- Wilcoxon test result
