# LogReg-L2 Explainability Report

## Model Context

Target: Biopsy
Scenario: Dx Included
Model: LogReg-L2
Decision threshold: 0.50

## Why This Model Was Selected

PR-AUC = 0.1840
MCC = 0.1705
Recall = 0.4582
Specificity = 0.8180

Paired comparison with ExtraTrees showed no clear PR-AUC/MCC superiority,
while LogReg-L2 provided higher sensitivity.

## Global SHAP Importance

_Based on 25 outer folds (5×5 RepeatedStratifiedKFold). Global mean |SHAP| aggregates out-of-fold validation records; the same observation may appear in multiple repeats._

| Rank | Feature | Mean_Abs_SHAP | Mean_SHAP | SHAP_Std |
| --- | --- | --- | --- | --- |
| 1 | hormonal_answered | 0.1797 | 0.0053 | 0.2671 |
| 2 | Hormonal_Contraceptives_years | 0.1142 | -0.0058 | 0.1686 |
| 3 | Hormonal_Contraceptives | 0.0685 | 0.0036 | 0.0845 |
| 4 | STDs_syphilis | 0.0474 | 0.0022 | 0.1590 |
| 5 | First_sexual_intercourse | 0.0460 | -0.0023 | 0.0884 |
| 6 | STDs_vulvo_perineal_condylomatosis | 0.0430 | -0.0072 | 0.0881 |
| 7 | STDs_HIV | 0.0422 | -0.0015 | 0.1474 |
| 8 | Early_sexual_debut_flag | 0.0415 | -0.0009 | 0.0733 |
| 9 | Num_of_pregnancies | 0.0405 | -0.0040 | 0.0636 |
| 10 | STDs_condylomatosis | 0.0394 | -0.0067 | 0.0808 |
| 11 | iud_answered | 0.0387 | -0.0012 | 0.0798 |
| 12 | Dx_HPV | 0.0366 | -0.0023 | 0.1230 |
| 13 | Smokes_years | 0.0363 | 0.0020 | 0.0791 |
| 14 | Dx_Cancer | 0.0332 | -0.0022 | 0.1116 |
| 15 | STDs | 0.0309 | -0.0032 | 0.0559 |

## SHAP Direction

Positive SHAP → prediction contribution toward Biopsy = 1.
Negative SHAP → prediction contribution toward Biopsy = 0.

> SHAP values describe model contribution, not causal effect.

| Rank | Feature | Mean_SHAP | Mean_Abs_SHAP |
| --- | --- | --- | --- |
| 1 | hormonal_answered | 0.0053 | 0.1797 |
| 2 | Hormonal_Contraceptives_years | -0.0058 | 0.1142 |
| 3 | Hormonal_Contraceptives | 0.0036 | 0.0685 |
| 4 | STDs_syphilis | 0.0022 | 0.0474 |
| 5 | First_sexual_intercourse | -0.0023 | 0.0460 |
| 6 | STDs_vulvo_perineal_condylomatosis | -0.0072 | 0.0430 |
| 7 | STDs_HIV | -0.0015 | 0.0422 |
| 8 | Early_sexual_debut_flag | -0.0009 | 0.0415 |
| 9 | Num_of_pregnancies | -0.0040 | 0.0405 |
| 10 | STDs_condylomatosis | -0.0067 | 0.0394 |
| 11 | iud_answered | -0.0012 | 0.0387 |
| 12 | Dx_HPV | -0.0023 | 0.0366 |
| 13 | Smokes_years | 0.0020 | 0.0363 |
| 14 | Dx_Cancer | -0.0022 | 0.0332 |
| 15 | STDs | -0.0032 | 0.0309 |

## Logistic Regression Coefficients

> Coefficients are not causal effects.

| Rank | Feature | Coefficient | Abs_Coefficient | Direction |
| --- | --- | --- | --- | --- |
| 1 | hormonal_answered | 0.2656 | 0.2656 | positive (higher log-odds of Biopsy=1) |
| 2 | Hormonal_Contraceptives_years | 0.1646 | 0.1646 | positive (higher log-odds of Biopsy=1) |
| 3 | STDs_syphilis | -0.1585 | 0.1585 | negative (lower log-odds of Biopsy=1) |
| 4 | STDs_HIV | 0.1353 | 0.1353 | positive (higher log-odds of Biopsy=1) |
| 5 | Dx_CIN | 0.1187 | 0.1187 | positive (higher log-odds of Biopsy=1) |
| 6 | Dx_HPV | 0.1142 | 0.1142 | positive (higher log-odds of Biopsy=1) |
| 7 | STDs_genital_herpes | 0.1098 | 0.1098 | positive (higher log-odds of Biopsy=1) |
| 8 | Dx_Cancer | 0.1033 | 0.1033 | positive (higher log-odds of Biopsy=1) |
| 9 | STDs_vaginal_condylomatosis | -0.0947 | 0.0947 | negative (lower log-odds of Biopsy=1) |
| 10 | STDs_HPV | -0.0945 | 0.0945 | negative (lower log-odds of Biopsy=1) |
| 11 | Dx | 0.0897 | 0.0897 | positive (higher log-odds of Biopsy=1) |
| 12 | std_duration | -0.0849 | 0.0849 | negative (lower log-odds of Biopsy=1) |
| 13 | STDs_vulvo_perineal_condylomatosis | 0.0840 | 0.0840 | positive (higher log-odds of Biopsy=1) |
| 14 | STDs_condylomatosis | 0.0767 | 0.0767 | positive (higher log-odds of Biopsy=1) |
| 15 | Smokes_years | 0.0685 | 0.0685 | positive (higher log-odds of Biopsy=1) |

## Odds Ratios

> Because continuous predictors are standardized before Logistic Regression, their odds ratios generally correspond to a one-standard-deviation increase in the transformed predictor rather than a one-unit increase in the original measurement scale. Binary features are also scaled by StandardScaler in this pipeline, so their odds ratios reflect a one-SD change in the scaled binary indicator.

| Rank | Feature | Coefficient | Abs_Coefficient | Odds_Ratio | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | hormonal_answered | 0.2656 | 0.2656 | 1.3042 | positive (higher log-odds of Biopsy=1) |
| 2 | Hormonal_Contraceptives_years | 0.1646 | 0.1646 | 1.1790 | positive (higher log-odds of Biopsy=1) |
| 3 | STDs_syphilis | -0.1585 | 0.1585 | 0.8534 | negative (lower log-odds of Biopsy=1) |
| 4 | STDs_HIV | 0.1353 | 0.1353 | 1.1448 | positive (higher log-odds of Biopsy=1) |
| 5 | Dx_CIN | 0.1187 | 0.1187 | 1.1260 | positive (higher log-odds of Biopsy=1) |
| 6 | Dx_HPV | 0.1142 | 0.1142 | 1.1209 | positive (higher log-odds of Biopsy=1) |
| 7 | STDs_genital_herpes | 0.1098 | 0.1098 | 1.1160 | positive (higher log-odds of Biopsy=1) |
| 8 | Dx_Cancer | 0.1033 | 0.1033 | 1.1088 | positive (higher log-odds of Biopsy=1) |
| 9 | STDs_vaginal_condylomatosis | -0.0947 | 0.0947 | 0.9097 | negative (lower log-odds of Biopsy=1) |
| 10 | STDs_HPV | -0.0945 | 0.0945 | 0.9098 | negative (lower log-odds of Biopsy=1) |
| 11 | Dx | 0.0897 | 0.0897 | 1.0939 | positive (higher log-odds of Biopsy=1) |
| 12 | std_duration | -0.0849 | 0.0849 | 0.9186 | negative (lower log-odds of Biopsy=1) |
| 13 | STDs_vulvo_perineal_condylomatosis | 0.0840 | 0.0840 | 1.0877 | positive (higher log-odds of Biopsy=1) |
| 14 | STDs_condylomatosis | 0.0767 | 0.0767 | 1.0797 | positive (higher log-odds of Biopsy=1) |
| 15 | Smokes_years | 0.0685 | 0.0685 | 1.0709 | positive (higher log-odds of Biopsy=1) |

## Coefficient Stability

| Feature | Coefficient_Mean | Coefficient_Std | Coefficient_Median | Positive_Fold_Rate | Negative_Fold_Rate | Zero_Fold_Rate | N_Folds_Present | Direction_Stability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hormonal_answered | 0.2656 | 0.0286 | 0.2688 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| Hormonal_Contraceptives_years | 0.1646 | 0.0483 | 0.1565 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| STDs_syphilis | -0.1585 | 0.0139 | -0.1572 | 0.0000 | 1.0000 | 0.0000 | 25 | stable negative |
| STDs_HIV | 0.1353 | 0.0338 | 0.1399 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| Dx_CIN | 0.1187 | 0.0270 | 0.1264 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| Dx_HPV | 0.1142 | 0.0189 | 0.1147 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| STDs_genital_herpes | 0.1098 | 0.0087 | 0.1087 | 1.0000 | 0.0000 | 0.0000 | 20 | stable positive |
| Dx_Cancer | 0.1033 | 0.0219 | 0.1020 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| STDs_vaginal_condylomatosis | -0.0947 | 0.0142 | -0.0938 | 0.0000 | 1.0000 | 0.0000 | 25 | stable negative |
| STDs_HPV | -0.0945 | 0.0139 | -0.0984 | 0.0000 | 1.0000 | 0.0000 | 24 | stable negative |
| Dx | 0.0897 | 0.0218 | 0.0898 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| std_duration | -0.0849 | 0.0152 | -0.0894 | 0.0000 | 1.0000 | 0.0000 | 25 | stable negative |
| STDs_vulvo_perineal_condylomatosis | 0.0840 | 0.0264 | 0.0852 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| STDs_condylomatosis | 0.0767 | 0.0265 | 0.0808 | 1.0000 | 0.0000 | 0.0000 | 25 | stable positive |
| Smokes_years | 0.0685 | 0.0453 | 0.0819 | 0.8400 | 0.1600 | 0.0000 | 25 | stable positive |

## Dx Feature Contribution

| Feature | SHAP_Rank | Mean_Abs_SHAP |
| --- | --- | --- |
| Dx | 16 | 0.0305 |
| Dx_Cancer | 14 | 0.0332 |
| Dx_CIN | 20 | 0.0273 |
| Dx_HPV | 12 | 0.0366 |

## Missingness Indicator Contribution

| Feature | Category | SHAP_Rank | Mean_Abs_SHAP |
| --- | --- | --- | --- |
| std_section_answered | Data availability / missingness indicators | 19 | 0.0276 |
| smokes_answered | Data availability / missingness indicators | 24 | 0.0236 |
| hormonal_answered | Data availability / missingness indicators | 1 | 0.1797 |
| iud_answered | Data availability / missingness indicators | 11 | 0.0387 |

## False Negative Analysis

Out-of-fold false negatives (True=1, Pred=0 at threshold=0.50): **149** validation records.

_Exploratory analysis — small positive-class sample; avoid automatic clinical inference._

| Feature | Mean_Abs_SHAP_TP | Mean_Abs_SHAP_FN | Difference | N_TP_Records | N_FN_Records |
| --- | --- | --- | --- | --- | --- |
| Hormonal_Contraceptives_years | 0.2002 | 0.1142 | -0.0860 | 126 | 149 |
| hormonal_answered | 0.1077 | 0.1041 | -0.0036 | 126 | 149 |
| Hormonal_Contraceptives | 0.0631 | 0.0715 | 0.0084 | 126 | 149 |
| First_sexual_intercourse | 0.0385 | 0.0530 | 0.0145 | 126 | 149 |
| Early_sexual_debut_flag | 0.0353 | 0.0482 | 0.0129 | 126 | 149 |
| smokes_answered | 0.0111 | 0.0397 | 0.0285 | 126 | 149 |
| iud_answered | 0.0318 | 0.0393 | 0.0075 | 126 | 149 |
| Num_of_pregnancies | 0.0405 | 0.0383 | -0.0022 | 126 | 149 |
| STDs_vulvo_perineal_condylomatosis | 0.0902 | 0.0341 | -0.0562 | 126 | 149 |
| IUD_years | 0.0293 | 0.0333 | 0.0040 | 126 | 149 |
| Smokes_years | 0.0584 | 0.0325 | -0.0259 | 126 | 149 |
| std_section_answered | 0.0147 | 0.0314 | 0.0167 | 126 | 149 |
| STDs_condylomatosis | 0.0796 | 0.0312 | -0.0483 | 126 | 149 |
| STDs_HIV | 0.1695 | 0.0287 | -0.1408 | 126 | 149 |
| IUD | 0.0391 | 0.0279 | -0.0113 | 126 | 149 |

## Local Explanations

_Model behaviour examples only — not clinical case interpretation._

| Case_Type | Original_Row_Index | Repeat | Fold | Fold_ID | True_Label | Predicted_Probability | Predicted_Class | Contributor_Type | Feature | SHAP_Value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | positive | STDs_vulvo_perineal_condylomatosis | 0.2646 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | positive | STDs_condylomatosis | 0.2269 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | positive | STDs | 0.1845 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | positive | STDs_number | 0.1170 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | positive | hormonal_answered | 0.1166 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | negative | IUD_years | -0.1368 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | negative | IUD | -0.1263 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | negative | STDs_Number_of_diagnosis | -0.1076 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | negative | Hormonal_Contraceptives_years | -0.0722 |
| correctly_predicted_positive | 203 | 1 | 1 | 1 | 1 | 0.5343 | 1 | negative | Smokes_years | -0.0594 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | positive | Hormonal_Contraceptives_years | 0.3140 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | positive | hormonal_answered | 0.1166 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | positive | Early_sexual_debut_flag | 0.0551 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | positive | Hormonal_Contraceptives | 0.0392 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | positive | Smokes | 0.0342 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | negative | IUD | -0.1263 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | negative | IUD_years | -0.0855 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | negative | Smokes_years | -0.0594 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | negative | Smoking_years_ratio | -0.0336 |
| false_negative | 103 | 1 | 1 | 1 | 1 | 0.4510 | 0 | negative | Dx_CIN | -0.0270 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | positive | Hormonal_Contraceptives_years | 0.5156 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | positive | hormonal_answered | 0.1166 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | positive | Early_sexual_debut_flag | 0.0551 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | positive | Hormonal_Contraceptives | 0.0392 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | positive | Smokes | 0.0342 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | negative | Smokes_years | -0.0594 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | negative | First_sexual_intercourse | -0.0489 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | negative | Age | -0.0376 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | negative | Smoking_years_ratio | -0.0336 |
| false_positive | 4 | 1 | 1 | 1 | 0 | 0.5469 | 1 | negative | Dx_CIN | -0.0270 |

## SHAP vs Coefficient Comparison

_Coefficient magnitude describes the fitted linear model parameter, whereas SHAP represents contribution to predictions relative to the explainer baseline._

| Feature | SHAP_Rank | Mean_Abs_SHAP | Coefficient_Mean | Abs_Coefficient_Mean | Coefficient_Direction_Stability |
| --- | --- | --- | --- | --- | --- |
| hormonal_answered | 1 | 0.1797 | 0.2656 | 0.2656 | stable positive |
| Hormonal_Contraceptives_years | 2 | 0.1142 | 0.1646 | 0.1646 | stable positive |
| Hormonal_Contraceptives | 3 | 0.0685 | 0.0631 | 0.0631 | stable positive |
| STDs_syphilis | 4 | 0.0474 | -0.1585 | 0.1585 | stable negative |
| First_sexual_intercourse | 5 | 0.0460 | -0.0569 | 0.0569 | stable negative |
| STDs_vulvo_perineal_condylomatosis | 6 | 0.0430 | 0.0840 | 0.0840 | stable positive |
| STDs_HIV | 7 | 0.0422 | 0.1353 | 0.1353 | stable positive |
| Early_sexual_debut_flag | 8 | 0.0415 | -0.0587 | 0.0587 | stable negative |
| Num_of_pregnancies | 9 | 0.0405 | 0.0367 | 0.0367 | mixed |
| STDs_condylomatosis | 10 | 0.0394 | 0.0767 | 0.0767 | stable positive |
| iud_answered | 11 | 0.0387 | 0.0545 | 0.0545 | stable positive |
| Dx_HPV | 12 | 0.0366 | 0.1142 | 0.1142 | stable positive |
| Smokes_years | 13 | 0.0363 | 0.0685 | 0.0685 | stable positive |
| Dx_Cancer | 14 | 0.0332 | 0.1033 | 0.1033 | stable positive |
| STDs | 15 | 0.0309 | 0.0498 | 0.0498 | stable positive |

## Correlated Feature Warning

> Strongly correlated predictors may share or redistribute attribution. Therefore, a relatively low SHAP value does not necessarily imply that a correlated feature contains no predictive information.

Observed correlations in this dataset include:
- Age ↔ Sexual_activity_duration (≈ 0.95)
- Smokes ↔ Smoking_status_Sigara_iciyor (≈ 1.00)
- Smokes_years ↔ Smoking_years_ratio (≈ 0.95)

## Interpretation Limitations

- SHAP is not causal.
- Coefficients are not causal effects.
- Correlated features can redistribute attribution.
- Small positive-class sample limits stability.
- Repeated-CV explanations contain repeated validation observations across repeats.

## Generated Artifacts

- `logreg_l2_shap_global.csv`
- `logreg_l2_coefficients.csv`
- `logreg_l2_coefficient_stability.csv`
- `logreg_l2_shap_vs_coefficients.csv`
- `logreg_l2_local_explanations.csv`
- `logreg_l2_false_negative_shap.csv`
- `logreg_l2_shap_records.csv`
- `logreg_l2_shap_beeswarm.png`
- `logreg_l2_shap_global_importance.png`
- `logreg_l2_explainability_report.md`
- `logreg_l2_shap_dependence_Hormonal_Contraceptives_years.png`
- `logreg_l2_shap_dependence_Num_of_pregnancies.png`
- `logreg_l2_shap_dependence_Smokes_years.png`