from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .constants import CIKTILAR_DIR


@st.cache_data(show_spinner=False)
def load_output_index() -> pd.DataFrame:
    index_path = CIKTILAR_DIR / "eda_preprocessing_uretilen_dosyalar_listesi.csv"
    if not index_path.exists():
        print(f"[dashboard:image_loader] missing index: {index_path}")
        return pd.DataFrame()
    return pd.read_csv(index_path)


def resolve_output_path(relative_path: str) -> Path:
    return CIKTILAR_DIR / str(relative_path).replace("\\", "/")


def image_records(prefix: str) -> list[dict]:
    df = load_output_index()
    if df.empty:
        return []
    subset = df[df["dosya"].astype(str).str.startswith(prefix)].copy()
    records: list[dict] = []
    for _, row in subset.iterrows():
        rel = str(row["dosya"])
        abs_path = resolve_output_path(rel)
        if not abs_path.exists():
            print(f"[dashboard:image_loader] missing file: {abs_path}")
        records.append(
            {
                "relative": rel,
                "path": abs_path,
                "description": str(row.get("aciklama", "")),
                "exists": abs_path.exists(),
            }
        )
    return records
