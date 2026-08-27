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
| kNN | 0.2141 | 0.0945 | 0.0327 | 0.9978 | 0.0587 | 0.6691 | 0.5152 |
| LogReg-L2 | 0.1843 | 0.1704 | 0.4582 | 0.8182 | 0.2236 | 0.6509 | 0.6382 |
| Stacking | 0.1813 | 0.1418 | 0.5673 | 0.7016 | 0.1906 | 0.6519 | 0.6345 |
| GradBoost | 0.1794 | 0.0968 | 0.0655 | 0.9863 | 0.0997 | 0.6478 | 0.5259 |
| ExtraTrees | 0.1793 | 0.1895 | 0.3855 | 0.8799 | 0.2451 | 0.6655 | 0.6327 |
| ElasticNet | 0.1722 | 0.1596 | 0.4509 | 0.8110 | 0.2148 | 0.6442 | 0.6309 |
| LightGBM | 0.1696 | 0.0883 | 0.1200 | 0.9563 | 0.1297 | 0.6041 | 0.5382 |
| RandomForest | 0.1622 | 0.1252 | 0.1709 | 0.9501 | 0.1747 | 0.6595 | 0.5605 |
| LogReg-L1 | 0.1602 | 0.1419 | 0.4364 | 0.8015 | 0.2006 | 0.6235 | 0.6189 |
| SVM-RBF | 0.1568 | 0.1246 | 0.2545 | 0.9021 | 0.1888 | 0.6277 | 0.5783 |
| XGBoost | 0.1515 | 0.0882 | 0.1782 | 0.9221 | 0.1521 | 0.6064 | 0.5501 |
| NaiveBayes | 0.1274 | 0.0697 | 0.9345 | 0.1700 | 0.1333 | 0.6340 | 0.5523 |
| Baseline | 0.0717 | 0.0168 | 0.0800 | 0.9368 | 0.0800 | 0.5084 | 0.5084 |

## Benchmark Summary

- Best PR-AUC: kNN — 0.2141
- Best MCC: ExtraTrees — 0.1895
- Highest Recall: NaiveBayes — 0.9345
- Highest Specificity: kNN — 0.9978

- Baseline PR-AUC: 0.0717
- kNN PR_AUC_Gain_vs_Baseline: +0.1424
- LogReg-L2 PR_AUC_Gain_vs_Baseline: +0.1126
- Stacking PR_AUC_Gain_vs_Baseline: +0.1096
- GradBoost PR_AUC_Gain_vs_Baseline: +0.1077
- ExtraTrees PR_AUC_Gain_vs_Baseline: +0.1077
- ElasticNet PR_AUC_Gain_vs_Baseline: +0.1005
- LightGBM PR_AUC_Gain_vs_Baseline: +0.0979
- RandomForest PR_AUC_Gain_vs_Baseline: +0.0905
- LogReg-L1 PR_AUC_Gain_vs_Baseline: +0.0886
- SVM-RBF PR_AUC_Gain_vs_Baseline: +0.0851
- XGBoost PR_AUC_Gain_vs_Baseline: +0.0798
- NaiveBayes PR_AUC_Gain_vs_Baseline: +0.0557
