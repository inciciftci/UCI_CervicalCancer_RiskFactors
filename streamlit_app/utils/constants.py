from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
CIKTILAR_DIR = PROJECT_ROOT / "ciktilar"
ARTIFACT_DIR = PROJECT_ROOT / "streamlit_app" / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "final_logreg_pipeline.joblib"

PRIMARY_MODEL = "LogReg-L2"
PRIMARY_C = 0.01
PRIMARY_THRESHOLD = 0.50
PRIMARY_SCENARIO = "Dx Included"

PAGES = [
    "Genel Bakış",
    "Model Karşılaştırma",
    "Explainability",
    "EDA",
    "Preprocessing",
    "Optimizasyon",
    "Model Tahmini",
    "Yöntem ve Sınırlılıklar",
]

FALLBACK_PRIMARY_METRICS = {
    "PR_AUC_Mean": 0.1840,
    "MCC_Mean": 0.1705,
    "Recall_Mean": 0.4582,
    "Specificity_Mean": 0.8180,
    "Precision_Mean": 0.1491,
    "F1_Mean": 0.2239,
    "ROC_AUC_Mean": 0.6490,
    "Balanced_Accuracy_Mean": 0.6381,
    "Accuracy_Mean": 0.7949,
}
