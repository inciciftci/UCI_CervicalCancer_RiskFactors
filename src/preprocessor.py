from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold

from .config import LEAKAGE_COLUMNS, PipelineConfig


def clean_column_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def validate_feature_matrix(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    *,
    leakage_columns: Optional[List[str]] = None,
) -> None:
    """Assert fold transform outputs are finite, aligned, and leakage-free."""
    leakage_columns = leakage_columns or list(LEAKAGE_COLUMNS)

    for col in leakage_columns:
        assert col not in X_train.columns, f"Leakage column in X_train: {col}"
        assert col not in X_val.columns, f"Leakage column in X_val: {col}"

    assert not X_train.isna().any().any(), "NaN in X_train"
    assert not X_val.isna().any().any(), "NaN in X_val"

    train_arr = X_train.to_numpy(dtype=float)
    val_arr = X_val.to_numpy(dtype=float)
    assert np.isfinite(train_arr).all(), "Non-finite values in X_train"
    assert np.isfinite(val_arr).all(), "Non-finite values in X_val"

    assert list(X_train.columns) == list(X_val.columns), "Train/val column mismatch"


class CervicalPreprocessor(BaseEstimator, TransformerMixin):
    """
    Domain-aware preprocessing + feature engineering + column selection.

    parity mode: global statistics on all fit data (legacy notebook reproduction only).
    production mode: statistics learned on train fold only; applied to validation fold.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.median_partners_: Optional[float] = None
        self.median_first_sex_: Optional[float] = None
        self.global_pregnancy_median_: Optional[float] = None
        self.pregnancy_medians_: Optional[Dict[str, float]] = None
        self.time_medians_: Optional[Dict[str, float]] = None
        self.feature_columns_: Optional[List[str]] = None
        self.column_name_map_: Optional[Dict[str, str]] = None
        self.variance_selector_: Optional[VarianceThreshold] = None

    def _quality_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # Age at first sexual intercourse cannot logically exceed current age.
        mask = out["First sexual intercourse"] > out["Age"]
        return out.loc[~mask].reset_index(drop=True)

    def _std_block(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        out = df.copy()

        # Missingness / data availability indicator (not a clinical risk factor).
        out["std_section_answered"] = out["STDs"].notna().astype(int)
        std_fill_cols = cfg.std_binary_columns + ["STDs", "STDs (number)"]
        out.loc[out["std_section_answered"].eq(0), std_fill_cols] = 0

        # Structural missingness: no diagnosis → time columns are not applicable.
        out["std_has_diagnosis"] = (out["STDs: Number of diagnosis"] > 0).astype(int)
        out["std_time_defined"] = (
            out["STDs: Time since first diagnosis"].notna()
            & out["STDs: Time since last diagnosis"].notna()
        ).astype(int)

        # Sentinel -1 separates "no diagnosis" from imputed continuous time values.
        out.loc[out["std_has_diagnosis"].eq(0), cfg.std_time_columns] = -1

        if self.time_medians_:
            for col in cfg.std_time_columns:
                needs_impute = out["std_has_diagnosis"].eq(1) & out[col].isna()
                if needs_impute.any():
                    out.loc[needs_impute, col] = self.time_medians_[col]

        out["std_recent"] = (
            out["std_time_defined"].eq(1)
            & out["STDs: Time since last diagnosis"].le(2)
        ).astype(int)

        out["std_duration"] = (
            out["STDs: Time since first diagnosis"] - out["STDs: Time since last diagnosis"]
        ).where(out["std_time_defined"].eq(1), 0)

        return out

    def _flag_imputer(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for flag, yr in self.config.flag_year_pairs:
            key = flag.split()[0].lower()
            # Missingness / data availability indicator (not a clinical risk factor).
            out[f"{key}_answered"] = out[flag].notna().astype(int)
            mask = out[flag].isna()
            out.loc[mask, flag] = 0
            out.loc[mask, yr] = 0

        out.loc[out["Smokes (packs/year)"].isna(), "Smokes (packs/year)"] = 0
        return out

    def _continuous_imputer(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["age_bin"] = pd.cut(out["Age"], bins=self.config.age_bins)

        if self.pregnancy_medians_ is not None:
            for bin_label, median_val in self.pregnancy_medians_.items():
                mask = (out["age_bin"] == bin_label) & out["Num of pregnancies"].isna()
                out.loc[mask, "Num of pregnancies"] = median_val
            fallback = (
                self.global_pregnancy_median_
                if self.global_pregnancy_median_ is not None
                else 0.0
            )
            out["Num of pregnancies"] = out["Num of pregnancies"].fillna(fallback)
        else:
            # parity / unfitted: compute on current frame (legacy notebook behaviour)
            out["Num of pregnancies"] = out.groupby("age_bin", observed=False)[
                "Num of pregnancies"
            ].transform(lambda s: s.fillna(s.median()))

        if self.median_first_sex_ is not None:
            out["First sexual intercourse"] = out["First sexual intercourse"].fillna(
                self.median_first_sex_
            )
        if self.median_partners_ is not None:
            out["Number of sexual partners"] = out["Number of sexual partners"].fillna(
                self.median_partners_
            )

        return out.drop(columns=["age_bin"])

    def _feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["Sexual_activity_duration"] = out["Age"] - out["First sexual intercourse"]
        out["Early_sexual_debut_flag"] = (out["First sexual intercourse"] < 15).astype(int)
        out["Smoking_status_Sigara_iciyor"] = out["Smokes"].eq(1).astype(int)
        out["Smoking_years_ratio"] = np.divide(
            out["Smokes (years)"].to_numpy(dtype=float),
            out["Age"].to_numpy(dtype=float),
            out=np.zeros(len(out), dtype=float),
            where=out["Age"].to_numpy(dtype=float) > 0,
        )

        return out

    def _drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=self.config.all_drop_columns, errors="ignore")

    def _learn_statistics(self, df: pd.DataFrame) -> None:
        cfg = self.config
        tmp = df.copy()
        tmp["age_bin"] = pd.cut(tmp["Age"], bins=cfg.age_bins)

        bin_medians = (
            tmp.groupby("age_bin", observed=False)["Num of pregnancies"].median().to_dict()
        )
        global_median = float(df["Num of pregnancies"].median())
        self.global_pregnancy_median_ = global_median
        self.pregnancy_medians_ = {
            label: (float(val) if pd.notna(val) else global_median)
            for label, val in bin_medians.items()
        }

        self.median_partners_ = float(df["Number of sexual partners"].median())
        self.median_first_sex_ = float(df["First sexual intercourse"].median())

        self.time_medians_ = {}
        has_dx = df["STDs: Number of diagnosis"] > 0
        for col in cfg.std_time_columns:
            self.time_medians_[col] = (
                float(df.loc[has_dx, col].median()) if has_dx.any() else 0.0
            )

    def _remove_constant_features(
        self, X: pd.DataFrame, *, fit: bool
    ) -> pd.DataFrame:
        if self.config.mode == "parity":
            return X.loc[:, X.nunique() > 1]

        if fit:
            self.variance_selector_ = VarianceThreshold(threshold=0.0)
            arr = self.variance_selector_.fit_transform(X)
            kept = X.columns[self.variance_selector_.get_support()]
            return pd.DataFrame(arr, columns=kept, index=X.index)

        if self.variance_selector_ is None:
            raise RuntimeError("VarianceThreshold not fitted; call with fit=True first.")
        arr = self.variance_selector_.transform(X)
        kept = X.columns[self.variance_selector_.get_support()]
        return pd.DataFrame(arr, columns=kept, index=X.index)

    def fit(self, df: pd.DataFrame, y=None):
        cleaned = self._quality_filter(df)
        self._learn_statistics(cleaned)
        return self

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw df → featured df (target/leakage columns may still be present)."""
        out = self._drop_columns(
            self._feature_engineering(
                self._continuous_imputer(
                    self._flag_imputer(self._std_block(self._quality_filter(df)))
                )
            )
        )
        return out

    def prepare_xy(
        self,
        df: pd.DataFrame,
        y: pd.Series,
        *,
        fitted_columns: Optional[List[str]] = None,
        fit_variance: bool = False,
        validate: bool = False,
        X_val: Optional[pd.DataFrame] = None,
    ) -> tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
        """Featured df → model input X with cleaned column names."""
        cfg = self.config
        exclude = (
            list(cfg.leakage_columns)
            + list(cfg.all_drop_columns)
        )
        if cfg.exclude_dx_columns:
            exclude.extend(cfg.dx_columns)

        X = df.drop(columns=exclude, errors="ignore")

        if fitted_columns is None:
            X = self._remove_constant_features(X, fit=fit_variance or cfg.mode == "production")
            clean_names = [clean_column_name(c) for c in X.columns]
            name_map = {clean: orig for clean, orig in zip(clean_names, X.columns)}
            X = X.rename(columns=clean_column_name)
        else:
            orig_by_clean = self.column_name_map_ or {}
            selected = []
            for clean in fitted_columns:
                orig = orig_by_clean.get(clean, clean)
                if orig in X.columns:
                    selected.append(orig)
                elif clean in X.columns:
                    selected.append(clean)
            if selected:
                X = X.loc[:, selected]
            X = X.rename(columns=clean_column_name)
            X = X.reindex(columns=fitted_columns, fill_value=0.0)
            name_map = {clean: orig_by_clean.get(clean, clean) for clean in fitted_columns}

        if fitted_columns is None and len(name_map) != X.shape[1]:
            raise ValueError("Column name collision after clean_column_name().")

        if fitted_columns is None:
            self.feature_columns_ = list(X.columns)
            self.column_name_map_ = name_map

        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

        if validate and X_val is not None:
            validate_feature_matrix(X, X_val, leakage_columns=cfg.leakage_columns)

        return X, y, name_map

    def fit_transform_xy(
        self,
        df: pd.DataFrame,
        y: pd.Series,
        *,
        validate_df: Optional[pd.DataFrame] = None,
        validate_y: Optional[pd.Series] = None,
    ) -> tuple[pd.DataFrame, pd.Series, Dict[str, str]] | tuple[
        pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, Dict[str, str]
    ]:
        self.fit(df, y)
        featured = self.transform_dataframe(df)
        X_train, y_aligned, name_map = self.prepare_xy(
            featured, y, fit_variance=True
        )

        if validate_df is None:
            return X_train, y_aligned, name_map

        featured_val = self.transform_dataframe(validate_df)
        y_val = validate_y if validate_y is not None else pd.Series(
            0, index=featured_val.index
        )
        X_val, y_val_aligned, _ = self.prepare_xy(
            featured_val,
            y_val,
            fitted_columns=self.feature_columns_,
        )
        validate_feature_matrix(
            X_train, X_val, leakage_columns=self.config.leakage_columns
        )
        return X_train, y_aligned, X_val, y_val_aligned, name_map
