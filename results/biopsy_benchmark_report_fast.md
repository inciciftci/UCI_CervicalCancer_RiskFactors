# Biopsy Outcome Prediction Benchmark

## Experimental Setup

Target: Biopsy

Primary experiment:
Dx Included

Ablation experiment:
Dx Excluded

Cross-validation:
5x5 RepeatedStratifiedKFold

Primary metric:
PR-AUC / Average Precision

Secondary metrics:
MCC, Recall, Specificity, Precision, F1, ROC-AUC, Balanced Accuracy

Classification threshold:
0.5

## Primary Benchmark — Dx Included

| Model | PR-AUC | MCC | Recall | Specificity | F1 | ROC-AUC | Bal. Acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogReg-L2 | 0.1840 | 0.1705 | 0.4582 | 0.8180 | 0.2239 | 0.6490 | 0.6381 |
| RandomForest | 0.1623 | 0.1231 | 0.1709 | 0.9491 | 0.1739 | 0.6554 | 0.5600 |
| Baseline | 0.0717 | 0.0168 | 0.0800 | 0.9368 | 0.0800 | 0.5084 | 0.5084 |

## Benchmark Summary

- Best PR-AUC: LogReg-L2 — 0.1840
- Best MCC: LogReg-L2 — 0.1705
- Highest Recall: LogReg-L2 — 0.4582
- Highest Specificity: RandomForest — 0.9491

- Baseline PR-AUC: 0.0717
- LogReg-L2 PR_AUC_Gain_vs_Baseline: +0.1123
- RandomForest PR_AUC_Gain_vs_Baseline: +0.0906

## Dx Ablation — Dx Excluded

| Model | PR-AUC | MCC | Recall | Specificity | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| LogReg-L2 | 0.1423 | 0.0969 | 0.4327 | 0.7436 | 0.1657 | 0.5994 |
| RandomForest | 0.1365 | 0.0613 | 0.1018 | 0.9575 | 0.1091 | 0.6282 |
| Baseline | 0.0717 | 0.0168 | 0.0800 | 0.9368 | 0.0800 | 0.5084 |

## Dx Contribution

| Model | PR-AUC Inc. | PR-AUC Exc. | Δ PR-AUC | MCC Inc. | MCC Exc. | Δ MCC | Recall Inc. | Recall Exc. | Δ Recall | Spec. Inc. | Spec. Exc. | Δ Spec. | F1 Inc. | F1 Exc. | Δ F1 | ROC-AUC Inc. | ROC-AUC Exc. | Δ ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogReg-L2 | 0.1840 | 0.1423 | +0.0417 | 0.1705 | 0.0969 | +0.0736 | 0.4582 | 0.4327 | +0.0255 | 0.8180 | 0.7436 | +0.0744 | 0.2239 | 0.1657 | +0.0581 | 0.6490 | 0.5994 | +0.0496 |
| RandomForest | 0.1623 | 0.1365 | +0.0257 | 0.1231 | 0.0613 | +0.0618 | 0.1709 | 0.1018 | +0.0691 | 0.9491 | 0.9575 | -0.0085 | 0.1739 | 0.1091 | +0.0648 | 0.6554 | 0.6282 | +0.0271 |
| Baseline | 0.0717 | 0.0717 | +0.0000 | 0.0168 | 0.0168 | +0.0000 | 0.0800 | 0.0800 | +0.0000 | 0.9368 | 0.9368 | +0.0000 | 0.0800 | 0.0800 | +0.0000 | 0.5084 | 0.5084 | +0.0000 |

_Positive delta (Included − Excluded) indicates Dx information improved model performance._
