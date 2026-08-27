from __future__ import annotations

import pandas as pd

from .config import PipelineConfig, TARGET_COLUMN


def build_target(df: pd.DataFrame, config: PipelineConfig) -> pd.Series:
    """Biopsy-positive outcome prediction target."""
    col = config.target_column
    if col not in df.columns:
        raise ValueError(f"Target column '{col}' not found in dataframe.")
    return df[col].astype(int)


def build_combined_target(df: pd.DataFrame, config: PipelineConfig) -> pd.Series:
    """Legacy alias — now equivalent to build_target (Biopsy only)."""
    return build_target(df, config)


def build_per_target(df: pd.DataFrame, config: PipelineConfig, target: str | None = None) -> pd.Series:
    col = target or config.target_column
    if col != config.target_column:
        raise ValueError(
            f"Only '{config.target_column}' is supported as target; got '{col}'."
        )
    return build_target(df, config)
