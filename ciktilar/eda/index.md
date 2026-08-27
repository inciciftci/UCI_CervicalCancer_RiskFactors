# EDA Ciktilar Indeksi

Sunum icin uretilen eda PNG dosyalari.

| Dosya | Aciklama | Kaynak | Durum |
| --- | --- | --- | --- |
| `eda/eda_dataset_genel_bakis_tablosu.png` | Veri seti genel bakis tablosu | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_dataset_columns_ozeti_tablosu.png` | Kolon isimleri / tipleri / eksik deger ozeti | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_target_dagilimi_biopsy.png` | Biopsy target dagilimi (class imbalance) | `build_target(df_filtered)` | OK |
| `eda/eda_target_oranlari_tablosu.png` | Biopsy=0/1 sayilari ve oranlari | `build_target(df_filtered)` | OK |
| `eda/eda_missing_values_tablosu.png` | Kolon bazinda missing count ve ratio | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_missing_values_barplot.png` | En cok missing iceren kolonlar bar chart | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_missing_values_top_features.png` | IUD / Hormonal / STD time vurgulu missing ozeti | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_missingness_pattern_ozeti.png` | Yapisal missingness mantigi ozeti | `CervicalPreprocessor._std_block()` | OK |
| `eda/eda_duplicate_ozeti.png` | Duplicate count ve oran ozeti | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_logical_quality_checks.png` | Mantiksal kalite kontrolleri ozeti | `CervicalPreprocessor._quality_filter()` | OK |
| `eda/eda_age_histogram.png` | Age histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_num_of_pregnancies_histogram.png` | Num of pregnancies histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_number_of_sexual_partners_histogram.png` | Number of sexual partners histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_first_sexual_intercourse_histogram.png` | First sexual intercourse histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_smokes_years_histogram.png` | Smokes (years) histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_smokes_packs_year_histogram.png` | Smokes (packs/year) histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_hormonal_contraceptives_years_histogram.png` | Hormonal Contraceptives (years) histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_iud_years_histogram.png` | IUD (years) histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_numeric_histograms_panel.png` | Onemli sayisal degiskenler panel histogram | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_numeric_boxplots.png` | Sayisal degiskenler boxplot grid | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_selected_feature_boxplots.png` | Secilmis ozellikler boxplot | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_binary_feature_positivity_rates.png` | Binary feature pozitiflik oranlari | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_categorical_feature_summary_table.png` | Secilmis kategorik/binary ozet tablo | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_smoking_status_distribution.png` | Smoking status turetilmis yapi dagilimi | `CervicalPreprocessor._feature_engineering()` | OK |
| `eda/eda_correlation_heatmap_full.png` | Numeric correlation heatmap | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_targets_correlation_heatmap.png` | Target kolonlari arasi korelasyon | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_correlation_with_biopsy.png` | Biopsy ile feature korelasyonlari | `src/data_loader.load_raw_data()` | OK |
| `eda/eda_high_correlation_warning.png` | Yuksek korelasyonlu feature ciftleri | `df_featured / final X matrix` | OK |