# Preprocessing Ciktilar Indeksi

Sunum icin uretilen preprocessing PNG dosyalari.

| Dosya | Aciklama | Kaynak | Durum |
| --- | --- | --- | --- |
| `preprocessing/preprocessing_logical_filtering_ozeti.png` | Logical filtering ozeti | `CervicalPreprocessor._quality_filter()` | OK |
| `preprocessing/preprocessing_removed_rows_ozeti.png` | Cikarma nedeni ve satir sayisi | `CervicalPreprocessor._quality_filter()` | OK |
| `preprocessing/preprocessing_leakage_drop_karari.png` | Leakage kolonlari ve nedenleri | `config/columns.yaml leakage_columns` | OK |
| `preprocessing/preprocessing_dx_senaryo_ozeti.png` | Dx Included vs Dx Excluded senaryo ozeti | `config/columns.yaml dx_columns` | OK |
| `preprocessing/preprocessing_drop_kararlari_tablosu.png` | Drop edilen kolonlar ve nedenleri | `config/columns.yaml` | OK |
| `preprocessing/preprocessing_feature_engineering_ozeti.png` | Olusturulan feature family ozeti | `CervicalPreprocessor pipeline steps` | OK |
| `preprocessing/preprocessing_std_features_ozeti.png` | STD engineered feature aciklamalari | `CervicalPreprocessor._std_block()` | OK |
| `preprocessing/preprocessing_missingness_indicators_tablosu.png` | Missingness indicator aciklamalari | `CervicalPreprocessor._flag_imputer()` | OK |
| `preprocessing/preprocessing_smoking_features_ozeti.png` | Smoking feature engineering ozeti | `CervicalPreprocessor._feature_engineering()` | OK |
| `preprocessing/preprocessing_hormonal_iud_features_ozeti.png` | Hormonal / IUD feature ozeti | `CervicalPreprocessor._flag_imputer()` | OK |
| `preprocessing/preprocessing_other_engineered_features.png` | Diger engineered feature ozeti | `CervicalPreprocessor._feature_engineering()` | OK |
| `preprocessing/preprocessing_imputation_strategy_tablosu.png` | Imputasyon stratejisi ozeti | `CervicalPreprocessor + config/columns.yaml` | OK |
| `preprocessing/preprocessing_fold_safe_imputation_ozeti.png` | Fold-safe imputation ozeti | `CervicalPreprocessor production vs parity mode` | OK |
| `preprocessing/preprocessing_final_matrix_sanity_checks.png` | Final matrix sanity checks | `run_parity_check() -> X` | OK |
| `preprocessing/preprocessing_final_feature_groups_tablosu.png` | Final feature mantiksal gruplari | `run_parity_check() feature columns` | OK |
| `preprocessing/preprocessing_correlated_feature_warning.png` | Yuksek korelasyonlu feature uyarisi | `final X correlation matrix` | OK |
| `preprocessing/preprocessing_model_features_correlation_heatmap.png` | Modele giren tum feature korelasyon heatmap | `run_parity_check() final X matrix` | OK |
| `preprocessing/preprocessing_modeling_ready_summary.png` | Modeling-ready ozet | `CervicalPreprocessor + config/columns.yaml` | OK |