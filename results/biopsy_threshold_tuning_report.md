# Biopsy Threshold Tuning — Finalist Models

## Experimental Setup

Primary scenario: Dx Included
Outer CV: 5x5 RepeatedStratifiedKFold
Inner threshold CV: StratifiedKFold (n_splits=5)
Threshold selection data: outer-training OOF predictions only
Default threshold: 0.50
Threshold strategy: Maximize MCC

## Finalist Models

- ExtraTrees
- LogReg-L2
- Stacking

## Default vs Tuned Threshold

| Model | Threshold Mean | MCC 0.5 | MCC Tuned | Δ MCC | Recall 0.5 | Recall Tuned | Δ Recall | F1 0.5 | F1 Tuned | Δ F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 0.5356 | 0.1778 | 0.1214 | -0.0564 | 0.3673 | 0.2982 | -0.0691 | 0.2352 | 0.1804 | -0.0548 |
| LogReg-L2 | 0.6312 | 0.1705 | 0.1461 | -0.0243 | 0.4582 | 0.2764 | -0.1818 | 0.2239 | 0.2012 | -0.0227 |
| Stacking | 0.5396 | 0.1326 | 0.1226 | -0.0100 | 0.5527 | 0.3600 | -0.1927 | 0.1847 | 0.1795 | -0.0052 |

## Recall–Specificity Trade-off

| Model | Recall 0.5 | Recall Tuned | Spec 0.5 | Spec Tuned | Δ Spec | Precision Tuned |
| --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 0.3673 | 0.2982 | 0.8802 | 0.8702 | -0.0099 | 0.1397 |
| LogReg-L2 | 0.4582 | 0.2764 | 0.8180 | 0.9071 | 0.0891 | 0.1729 |
| Stacking | 0.5527 | 0.3600 | 0.6989 | 0.8268 | 0.1279 | 0.1320 |

## Threshold Stability

| Model | Threshold Mean | Median | Std | Min | Max | Instability | Recall Constraint SR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 0.5356 | 0.5200 | 0.0839 | 0.3600 | 0.7000 | — | 1.0000 |
| LogReg-L2 | 0.6312 | 0.6000 | 0.1062 | 0.5100 | 0.8100 | — | 1.0000 |
| Stacking | 0.5396 | 0.5300 | 0.0397 | 0.4600 | 0.6600 | — | 1.0000 |

_PR-AUC (threshold-independent) mean across folds: 0.1826_
