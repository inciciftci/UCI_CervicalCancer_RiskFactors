from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.components.layout import render_global_footer, render_top_bar
from streamlit_app.components.navigation import (
    PAGE_COMPARISON,
    PAGE_DATA_METHODS,
    PAGE_EXPLAINABILITY,
    PAGE_OPTIMIZATION,
    PAGE_PANEL,
    PAGE_PREDICTION,
    PAGE_LABELS,
    ensure_active_page,
    navigate_to,
    render_bottom_nav,
)
from streamlit_app.components.styles import inject_global_styles
from streamlit_app.pages.explainability import render as render_explainability
from streamlit_app.pages.methods import render as render_data_methods
from streamlit_app.pages.model_comparison import render as render_model_comparison
from streamlit_app.pages.optimization import render as render_optimization
from streamlit_app.pages.overview import render as render_panel
from streamlit_app.pages.prediction_page import render as render_prediction
from streamlit_app.utils.data_loader import dataset_snapshot, load_local_dataset
from streamlit_app.utils.model_loader import load_or_create_final_model, prediction_sanity_check
from streamlit_app.utils.result_loader import (
    extract_primary_metrics,
    load_benchmark_results,
    load_coeff_stability,
    load_coefficients,
    load_false_negative_shap,
    load_flaml_frequency,
    load_flaml_paired,
    load_flaml_vs_logreg,
    load_optuna_comparison,
    load_optuna_outer_folds,
    load_shap_global,
    load_shap_records,
    load_shap_vs_coef,
)

st.set_page_config(
    page_title="Cervical Cancer Dashboard",
    page_icon="🧬",
    layout="wide",
)
inject_global_styles()

benchmark_df = load_benchmark_results()
context = {
    "benchmark_df": benchmark_df,
    "primary_metrics": extract_primary_metrics(benchmark_df),
    "dataset_snapshot": dataset_snapshot(),
    "optuna_comparison_df": load_optuna_comparison(),
    "optuna_outer_folds_df": load_optuna_outer_folds(),
    "flaml_vs_logreg_df": load_flaml_vs_logreg(),
    "flaml_paired_df": load_flaml_paired(),
    "flaml_freq_df": load_flaml_frequency(),
    "shap_global_df": load_shap_global(),
    "shap_records_df": load_shap_records(),
    "coef_df": load_coefficients(),
    "coef_stability_df": load_coeff_stability(),
    "shap_vs_coef_df": load_shap_vs_coef(),
    "fn_shap_df": load_false_negative_shap(),
    "model_bundle": load_or_create_final_model(),
}
try:
    context["local_dataset_df"] = load_local_dataset()
except Exception as exc:
    print(f"[dashboard:app] local dataset unavailable: {exc}")
    context["local_dataset_df"] = pd.DataFrame()

sanity = prediction_sanity_check()
context["prediction_sanity"] = sanity

selected = ensure_active_page(default_page=PAGE_PANEL)
search_placeholders = {
    PAGE_PANEL: "Model, metrik veya vaka ara",
    PAGE_PREDICTION: "Feature veya alan ara",
    PAGE_COMPARISON: "Model ara",
    PAGE_EXPLAINABILITY: "Feature ara",
    PAGE_DATA_METHODS: "Değişken veya yöntem ara",
    PAGE_OPTIMIZATION: "Deney veya metrik ara",
}
search_items = [
    {"title": "LogReg-L2", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Ana model ve genel performans özeti", "keywords": ["logreg-l2", "logreg", "model"]},
    {"title": "PR-AUC", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Dengesiz veri için temel ayrıştırma metriği", "keywords": ["pr-auc", "precision recall", "auc"]},
    {"title": "Recall", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Pozitif vakaları yakalama duyarlılığı", "keywords": ["recall", "duyarlilik"]},
    {"title": "MCC", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Sınıf dengesizliğinde dengeli metrik", "keywords": ["mcc", "matthews"]},
    {"title": "Accuracy", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Toplam doğru tahmin oranı", "keywords": ["accuracy", "dogruluk"]},
    {"title": "Specificity", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Negatif sınıfı doğru ayırma oranı", "keywords": ["specificity", "ozgulluk"]},
    {"title": "Biopsy", "page": PAGE_PANEL, "page_label": PAGE_LABELS[PAGE_PANEL], "description": "Hedef değişken ve risk olasılığı bağlamı", "keywords": ["biopsy", "biyopsi"]},
    {"title": "Age / Yaş", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Temel demografik giriş değişkeni", "keywords": ["age", "yas"], "section": "Temel Bilgiler"},
    {"title": "Num of pregnancies", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Gebelik sayısı değişkeni", "keywords": ["num of pregnancies", "pregnancies"], "section": "Temel Bilgiler"},
    {"title": "First sexual intercourse", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "İlk cinsel ilişki yaşı bilgisi", "keywords": ["first sexual intercourse"], "section": "Cinsel Öykü"},
    {"title": "Smokes", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Sigara kullanımına ait giriş alanı", "keywords": ["smokes", "smoking"], "section": "Sigara"},
    {"title": "Hormonal Contraceptives", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Hormonal kontraseptif özellikleri", "keywords": ["hormonal contraceptives", "hormonal"], "section": "Hormonal / IUD"},
    {"title": "IUD", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Rahim içi araç ile ilişkili alanlar", "keywords": ["iud"], "section": "Hormonal / IUD"},
    {"title": "STDs", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Cinsel yolla bulaşan hastalık değişkenleri", "keywords": ["stds", "cybh", "std"], "section": "STD / CYBH"},
    {"title": "Dx", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "Geçmiş tanılara dair Dx değişken grubu", "keywords": ["dx"], "section": "Geçmiş Tanılar"},
    {"title": "HPV", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "HPV ile ilişkili giriş alanları", "keywords": ["hpv", "dx:hpv", "stds:hpv"], "section": "Geçmiş Tanılar"},
    {"title": "CIN", "page": PAGE_PREDICTION, "page_label": PAGE_LABELS[PAGE_PREDICTION], "description": "CIN tanı geçmişi giriş alanı", "keywords": ["cin", "dx:cin"], "section": "Geçmiş Tanılar"},
    {"title": "kNN", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Karşılaştırılan baseline model", "keywords": ["knn", "k-nearest neighbors"]},
    {"title": "ExtraTrees", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Ağaç tabanlı karşılaştırma modeli", "keywords": ["extratrees", "extra trees"]},
    {"title": "Stacking", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Ensemble stacking performansı", "keywords": ["stacking", "ensemble"]},
    {"title": "LogReg-L2", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Ana modelin diğer modellerle kıyası", "keywords": ["logreg-l2", "logreg"]},
    {"title": "PR-AUC", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Model bazlı PR-AUC karşılaştırması", "keywords": ["pr-auc", "precision recall"]},
    {"title": "Recall", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Model bazlı recall kıyası", "keywords": ["recall"]},
    {"title": "Specificity", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Model bazlı özgüllük kıyası", "keywords": ["specificity"]},
    {"title": "MCC", "page": PAGE_COMPARISON, "page_label": PAGE_LABELS[PAGE_COMPARISON], "description": "Model bazlı MCC kıyası", "keywords": ["mcc"]},
    {"title": "SHAP", "page": PAGE_EXPLAINABILITY, "page_label": PAGE_LABELS[PAGE_EXPLAINABILITY], "description": "Global ve lokal SHAP etkileri", "keywords": ["shap"]},
    {"title": "hormonal_answered", "page": PAGE_EXPLAINABILITY, "page_label": PAGE_LABELS[PAGE_EXPLAINABILITY], "description": "Türetilmiş feature etkisi", "keywords": ["hormonal_answered", "harmonal_answered"]},
    {"title": "STDs_HIV", "page": PAGE_EXPLAINABILITY, "page_label": PAGE_LABELS[PAGE_EXPLAINABILITY], "description": "HIV ilişkili feature katkısı", "keywords": ["stds_hiv", "hiv"]},
    {"title": "Dx_HPV", "page": PAGE_EXPLAINABILITY, "page_label": PAGE_LABELS[PAGE_EXPLAINABILITY], "description": "Tanı geçmişindeki HPV etkisi", "keywords": ["dx_hpv", "hpv"]},
    {"title": "coefficient", "page": PAGE_EXPLAINABILITY, "page_label": PAGE_LABELS[PAGE_EXPLAINABILITY], "description": "Katsayılar ve yön bilgisi", "keywords": ["coefficient", "coef", "katsayi"]},
    {"title": "false negative", "page": PAGE_EXPLAINABILITY, "page_label": PAGE_LABELS[PAGE_EXPLAINABILITY], "description": "Yanlış negatif vakaların analizi", "keywords": ["false negative", "yanlis negatif"]},
    {"title": "EDA", "page": PAGE_DATA_METHODS, "page_label": PAGE_LABELS[PAGE_DATA_METHODS], "description": "Keşifsel veri analizi bulguları", "keywords": ["eda", "exploratory data analysis"]},
    {"title": "missing values", "page": PAGE_DATA_METHODS, "page_label": PAGE_LABELS[PAGE_DATA_METHODS], "description": "Eksik veri örüntüleri ve yönetimi", "keywords": ["missing values", "eksik veri"]},
    {"title": "leakage", "page": PAGE_DATA_METHODS, "page_label": PAGE_LABELS[PAGE_DATA_METHODS], "description": "Data leakage kontrolleri", "keywords": ["leakage", "sizinti"]},
    {"title": "feature engineering", "page": PAGE_DATA_METHODS, "page_label": PAGE_LABELS[PAGE_DATA_METHODS], "description": "Türetilmiş değişken stratejileri", "keywords": ["feature engineering", "ozellik muhendisligi"]},
    {"title": "preprocessing", "page": PAGE_DATA_METHODS, "page_label": PAGE_LABELS[PAGE_DATA_METHODS], "description": "Ön işleme akışı ve adımları", "keywords": ["preprocessing", "on isleme"]},
    {"title": "correlation", "page": PAGE_DATA_METHODS, "page_label": PAGE_LABELS[PAGE_DATA_METHODS], "description": "Korelasyon temelli analiz notları", "keywords": ["correlation", "korelasyon"]},
    {"title": "Optuna", "page": PAGE_OPTIMIZATION, "page_label": PAGE_LABELS[PAGE_OPTIMIZATION], "description": "Hiperparametre optimizasyon deneyi", "keywords": ["optuna"]},
    {"title": "FLAML", "page": PAGE_OPTIMIZATION, "page_label": PAGE_LABELS[PAGE_OPTIMIZATION], "description": "AutoML tabanlı challenger araması", "keywords": ["flaml"]},
    {"title": "C", "page": PAGE_OPTIMIZATION, "page_label": PAGE_LABELS[PAGE_OPTIMIZATION], "description": "LogReg-L2 için optimize edilen C parametresi", "keywords": ["c", "regularization"]},
    {"title": "nested CV", "page": PAGE_OPTIMIZATION, "page_label": PAGE_LABELS[PAGE_OPTIMIZATION], "description": "Nested çapraz doğrulama tasarımı", "keywords": ["nested cv", "nested cross validation"]},
]
search_event = render_top_bar(
    search_placeholders.get(selected, "Model, metrik veya vaka ara"),
    search_items=search_items,
)
if search_event:
    navigate_to(search_event["page"], rerun=False)
    section = search_event.get("section")
    if section:
        st.session_state["active_section"] = section
    st.rerun()

if st.session_state.pop("_scroll_to_top", False):
    components.html("<script>window.scrollTo(0, 0);</script>", height=0, width=0)

page = st.session_state.active_page
if page == PAGE_PANEL:
    render_panel(context)
elif page == PAGE_PREDICTION:
    render_prediction(context)
elif page == PAGE_COMPARISON:
    render_model_comparison(context)
elif page == PAGE_EXPLAINABILITY:
    render_explainability(context)
elif page == PAGE_DATA_METHODS:
    render_data_methods(context)
elif page == PAGE_OPTIMIZATION:
    render_optimization(context)
else:
    render_panel(context)

render_global_footer()
render_bottom_nav(selected)
