from __future__ import annotations

import pandas as pd

RAW_FEATURE_GROUPS = {
    "Demographic": [
        "Age",
        "Num of pregnancies",
    ],
    "Sexual History": [
        "Number of sexual partners",
        "First sexual intercourse",
    ],
    "Smoking": [
        "Smokes",
        "Smokes (years)",
        "Smokes (packs/year)",
    ],
    "Hormonal Contraceptives": [
        "Hormonal Contraceptives",
        "Hormonal Contraceptives (years)",
    ],
    "IUD": [
        "IUD",
        "IUD (years)",
    ],
    "STDs": [
        "STDs",
        "STDs (number)",
        "STDs:condylomatosis",
        "STDs:cervical condylomatosis",
        "STDs:vaginal condylomatosis",
        "STDs:vulvo-perineal condylomatosis",
        "STDs:syphilis",
        "STDs:pelvic inflammatory disease",
        "STDs:genital herpes",
        "STDs:molluscum contagiosum",
        "STDs:AIDS",
        "STDs:HIV",
        "STDs:Hepatitis B",
        "STDs:HPV",
        "STDs: Number of diagnosis",
        "STDs: Time since first diagnosis",
        "STDs: Time since last diagnosis",
    ],
    "Dx": [
        "Dx:Cancer",
        "Dx:CIN",
        "Dx:HPV",
        "Dx",
    ],
}


def template_input_row(df: pd.DataFrame) -> dict:
    row: dict = {}
    for col in df.columns:
        series = df[col]
        if series.dropna().empty:
            row[col] = 0.0
            continue
        if set(series.dropna().unique()).issubset({0, 1}):
            row[col] = float(series.mode(dropna=True).iloc[0])
        else:
            row[col] = float(series.median())
    return row


def predict_single(bundle, input_row: dict) -> float:
    raw = pd.DataFrame([input_row])
    proba = bundle.predict_proba_from_raw(raw)[0]
    return float(proba)


def predict_batch(bundle, raw_df: pd.DataFrame) -> pd.Series:
    probas = bundle.predict_proba_from_raw(raw_df)
    return pd.Series(probas, index=raw_df.index, dtype=float)
