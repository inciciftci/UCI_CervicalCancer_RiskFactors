# Ciktilar Indeksi

Sunum ve rapor icin uretilen PNG ciktilar.

## Klasor Yapisi

- `benchmark/` — model karsilastirma ve paired comparison
- `shap/` — LogReg explainability gorselleri
- `optuna_logreg/` — Optuna HPO sonuclari
- `flaml/` — FLAML challenger sonuclari
- `final_ozet/` — final karar ve ozet

## Dosya Listesi

| Dosya | Aciklama | Kaynak |
| --- | --- | --- |
| `benchmark\benchmark_model_karsilastirma_tablosu.png` | 13 model ana metrik karsilastirma tablosu (OK) | `results\biopsy_dx_included_results.csv` |
| `benchmark\benchmark_pr_auc_siralama_grafigi.png` | PR-AUC siralama bar chart (OK) | `results\biopsy_dx_included_results.csv` |
| `benchmark\benchmark_mcc_siralama_grafigi.png` | MCC siralama bar chart (OK) | `results\biopsy_dx_included_results.csv` |
| `benchmark\benchmark_recall_specificity_karsilastirma.png` | Recall vs Specificity karsilastirma (OK) | `results\biopsy_dx_included_results.csv` |
| `benchmark\benchmark_finalist_ozeti.png` | Finalist modeller ozet tablosu (OK) | `results\biopsy_dx_included_results.csv` |
| `benchmark\logreg_vs_extratrees_paired_karsilastirma_tablosu.png` | LogReg vs ExtraTrees paired karsilastirma tablosu (OK) | `results\biopsy_dx_included_results.csv` |
| `benchmark\logreg_vs_extratrees_metric_delta_grafigi.png` | LogReg vs ExtraTrees metric delta grafigi (OK) | `results\biopsy_dx_included_results.csv` |
| `shap/logreg_shap_global_importance.png` | LogReg global SHAP importance (OK) | `results/explainability/logreg_l2_shap_global.csv` |
| `shap/logreg_shap_beeswarm.png` | LogReg SHAP beeswarm plot (OK) | `results/explainability/logreg_l2_shap_records.csv` |
| `shap/logreg_dx_feature_katkisi_tablosu.png` | Dx feature katkisi tablosu (OK) | `results/explainability/logreg_l2_shap_global.csv` |
| `shap/logreg_missingness_indicator_katkisi_tablosu.png` | Missingness indicator katkisi tablosu (OK) | `results/explainability/logreg_l2_shap_global.csv` |
| `shap/logreg_false_negative_analizi_tablosu.png` | False negative analizi tablosu (OK) | `results/explainability/logreg_l2_false_negative_shap.csv` |
| `shap/logreg_shap_vs_coefficient_tablosu.png` | SHAP vs coefficient tablosu (OK) | `results/explainability/logreg_l2_shap_vs_coefficients.csv` |
| `shap/logreg_coefficient_stability_tablosu.png` | Coefficient stability tablosu (OK) | `results/explainability/logreg_l2_coefficient_stability.csv` |
| `shap/logreg_shap_dependence_hormonal_contraceptives_years.png` | SHAP dependence plot — Hormonal_Contraceptives_years (OK) | `results/explainability/logreg_l2_shap_records.csv` |
| `shap/logreg_shap_dependence_num_of_pregnancies.png` | SHAP dependence plot — Num_of_pregnancies (OK) | `results/explainability/logreg_l2_shap_records.csv` |
| `shap/logreg_shap_dependence_smokes_years.png` | SHAP dependence plot — Smokes_years (OK) | `results/explainability/logreg_l2_shap_records.csv` |
| `optuna_logreg\optuna_logreg_untuned_vs_tuned_tablosu.png` | Untuned vs tuned karsilastirma tablosu (OK) | `results/optimization/logreg_l2_optuna_comparison.csv` |
| `optuna_logreg\optuna_logreg_metric_karsilastirma_grafigi.png` | Ana metrikler untuned vs tuned grafigi (OK) | `results/optimization/logreg_l2_optuna_comparison.csv` |
| `optuna_logreg\optuna_logreg_best_c_dagilimi.png` | Best C dagilimi histogram (OK) | `results/optimization/logreg_l2_optuna_outer_folds.csv` |
| `optuna_logreg\optuna_logreg_trial_gecmisi.png` | Optuna trial gecmisi (OK) | `results/optimization/logreg_l2_optuna_trials.csv` |
| `optuna_logreg\optuna_logreg_verdict_ozeti.png` | Optuna verdict ozeti (OK) | `results/optimization/logreg_l2_optuna_comparison.csv` |
| `flaml\flaml_vs_logreg_metric_karsilastirma.png` | FLAML vs LogReg ana metrik karsilastirma (OK) | `results/flaml/flaml_paired_comparison.csv` |
| `flaml\flaml_model_secim_sikligi.png` | FLAML model secim sikligi (OK) | `results/flaml/flaml_model_selection_frequency.csv` |
| `flaml\flaml_pr_auc_paired_wins.png` | PR-AUC paired fold wins (OK) | `results/flaml/flaml_paired_comparison.csv` |
| `flaml\flaml_performans_ozeti_tablosu.png` | FLAML performans ozeti tablosu (OK) | `results/flaml/flaml_vs_logreg_comparison.csv` |
| `flaml\flaml_best_estimator_dagilimi.png` | Best estimator dagilimi (OK) | `results/flaml/flaml_best_configs.csv` |
| `flaml\flaml_verdict_ozeti.png` | FLAML verdict ozeti (OK) | `results/flaml/flaml_paired_comparison.csv` |
| `final_ozet\final_model_karari_ozeti.png` | Final model karari ozeti (OK) | `results/biopsy_dx_included_results.csv + optimization + flaml` |
| `final_ozet\model_secim_sureci_akisi.png` | Model secim sureci akis diyagrami (OK) | `pipeline stages (synthetic diagram)` |
| `final_ozet\tum_ana_sonuclar_tek_bakis_tablosu.png` | Tum ana sonuclar tek bakis tablosu (OK) | `multiple results/ sources` |
| `final_ozet\current_checkpoint_ozeti.png` | Current checkpoint ozeti (OK) | `project status summary` |