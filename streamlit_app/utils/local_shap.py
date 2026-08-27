from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from .data_loader import load_local_dataset
from .model_loader import FinalModelBundle, load_or_create_final_model

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

MISSINGNESS_INDICATORS = {
    "hormonal_answered",
    "iud_answered",
    "smokes_answered",
    "std_section_answered",
}

SHAP_UNAVAILABLE_MESSAGE = (
    "SHAP açıklaması kullanılamıyor. `pip install shap` ile SHAP paketini yükleyebilirsiniz."
)

FEATURE_LABELS_TR = {
    "Age": "Yas",
    "Num_of_pregnancies": "Gebelik sayisi",
    "Number_of_sexual_partners": "Cinsel partner sayisi",
    "First_sexual_intercourse": "Ilk cinsel iliski yasi",
    "Hormonal_Contraceptives_years": "Hormonal kontraseptif kullanim suresi",
    "Dx_HPV": "Onceki HPV tanisi",
    "Dx_CIN": "Onceki CIN tanisi",
    "Dx_Cancer": "Onceki kanser tanisi",
    "Dx": "Gecmis tani (genel)",
    "Smokes_years": "Sigara kullanim suresi",
    "Smokes_packs_year": "Paket-yil",
    "IUD_years": "RIA (IUD) kullanim suresi",
    "std_section_answered": "STD bolumu yanitlandi",
    "smokes_answered": "Sigara bolumu yanitlandi",
    "hormonal_answered": "Hormonal bolum yanitlandi",
    "iud_answered": "IUD bolumu yanitlandi",
}


@dataclass
class LocalShapOutput:
    probability: float
    logit: float
    expected_value: float
    reconstructed_logit: float
    additivity_error: float
    transformed_row: pd.DataFrame
    contributions: pd.DataFrame


def _to_scalar_expected_value(expected_value) -> float:
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        arr = np.asarray(expected_value, dtype=float).reshape(-1)
        if arr.size == 0:
            return 0.0
        return float(arr[-1])
    return float(expected_value)


def _prepare_background_features(bundle: FinalModelBundle) -> pd.DataFrame:
    df = load_local_dataset()
    filtered = bundle.preprocessor._quality_filter(df)
    featured = bundle.preprocessor.transform_dataframe(filtered)
    dummy = pd.Series(np.zeros(len(featured), dtype=int))
    X_bg, _, _ = bundle.preprocessor.prepare_xy(
        featured,
        dummy,
        fitted_columns=bundle.feature_columns,
    )
    if len(X_bg) > 300:
        X_bg = X_bg.sample(n=300, random_state=42)
    return X_bg.reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def get_cached_local_shap_explainer() -> dict | None:
    if not SHAP_AVAILABLE:
        return None
    try:
        bundle = load_or_create_final_model()
        if bundle is None:
            return None
        scaler = bundle.model.named_steps["sc"]
        clf = bundle.model.named_steps["clf"]
        X_bg = _prepare_background_features(bundle)
        X_bg_scaled = scaler.transform(X_bg)
        explainer = shap.LinearExplainer(
            clf,
            X_bg_scaled,
            feature_perturbation="interventional",
        )
        return {
            "feature_columns": tuple(X_bg.columns),
            "explainer": explainer,
            "scaler": scaler,
            "clf": clf,
            "expected_value": _to_scalar_expected_value(explainer.expected_value),
        }
    except Exception as exc:
        print(f"[dashboard:local_shap] explainer unavailable: {exc}")
        return None


def explain_single_patient(bundle: FinalModelBundle, input_row: dict) -> LocalShapOutput | None:
    if not SHAP_AVAILABLE:
        return None
    context = get_cached_local_shap_explainer()
    if context is None:
        return None
    try:
        raw_df = pd.DataFrame([input_row])
        X_row = bundle.transform_raw_to_model_input(raw_df)
        row_columns = tuple(X_row.columns)
        if row_columns != context["feature_columns"]:
            print("[dashboard:local_shap] feature mismatch between explainer and prediction row.")
            return None

        scaler = context["scaler"]
        clf = context["clf"]
        explainer = context["explainer"]
        row_scaled = scaler.transform(X_row)
        shap_values = explainer.shap_values(row_scaled)

        if isinstance(shap_values, list):
            shap_arr = np.asarray(shap_values[-1], dtype=float)
        else:
            shap_arr = np.asarray(shap_values, dtype=float)
        shap_arr = shap_arr.reshape(1, -1)

        expected_value = float(context["expected_value"])
        logit = float(clf.decision_function(row_scaled)[0])
        reconstructed_logit = float(expected_value + shap_arr[0].sum())
        additivity_error = float(abs(logit - reconstructed_logit))
        probability = float(bundle.model.predict_proba(X_row)[0, 1])

        contributions = pd.DataFrame(
            {
                "feature": X_row.columns,
                "feature_value": X_row.iloc[0].to_numpy(dtype=float),
                "shap_value": shap_arr[0],
            }
        )
        contributions["abs_shap"] = contributions["shap_value"].abs()
        contributions = contributions.sort_values("abs_shap", ascending=False).reset_index(drop=True)

        return LocalShapOutput(
            probability=probability,
            logit=logit,
            expected_value=expected_value,
            reconstructed_logit=reconstructed_logit,
            additivity_error=additivity_error,
            transformed_row=X_row,
            contributions=contributions,
        )
    except Exception as exc:
        print(f"[dashboard:local_shap] local explanation failed: {exc}")
        return None


def pretty_feature_name(feature: str, column_name_map: dict[str, str]) -> str:
    original = column_name_map.get(feature, feature)
    cleaned_original = original.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_")
    return FEATURE_LABELS_TR.get(feature, FEATURE_LABELS_TR.get(cleaned_original, original))


def is_missingness_indicator(feature: str) -> bool:
    return feature in MISSINGNESS_INDICATORS
