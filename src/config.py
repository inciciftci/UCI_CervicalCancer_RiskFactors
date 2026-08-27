from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "columns.yaml"

TARGET_COLUMN = "Biopsy"
LEAKAGE_COLUMNS = ("Biopsy", "Hinselmann", "Schiller", "Citology")
RANDOM_STATE = 42


@dataclass
class PipelineConfig:
    target_column: str
    leakage_columns: List[str]
    drop_columns: List[str]
    engineered_drop_columns: List[str]
    std_binary_columns: List[str]
    std_count_columns: List[str]
    std_time_columns: List[str]
    dx_columns: List[str]
    flag_year_pairs: List[Tuple[str, str]]
    continuous_columns: List[str]
    age_bins: List[float]
    random_state: int = RANDOM_STATE
    cv_n_splits: int = 5
    cv_n_repeats: int = 5
    exclude_dx_columns: bool = False
    mode: str = "production"  # "parity" | "production"
    # Finalist threshold tuning (separate stage — does not affect benchmark)
    inner_cv_n_splits: int = 5
    threshold_min: float = 0.05
    threshold_max: float = 0.95
    threshold_step: float = 0.01
    threshold_strategy: str = "recall60_mcc"
    threshold_recall_min: float = 0.60

    @property
    def all_drop_columns(self) -> List[str]:
        """Manual domain drops + engineered-then-drop raw time columns."""
        return list(self.drop_columns) + list(self.engineered_drop_columns)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None, **overrides) -> "PipelineConfig":
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        pairs = [tuple(pair) for pair in raw["flag_year_pairs"]]
        cfg = cls(
            target_column=raw.get("target_column", TARGET_COLUMN),
            leakage_columns=raw.get("leakage_columns", list(LEAKAGE_COLUMNS)),
            drop_columns=raw.get("drop_columns", []),
            engineered_drop_columns=raw.get(
                "engineered_drop_columns",
                raw.get("std_time_columns", []),
            ),
            std_binary_columns=raw["std_binary_columns"],
            std_count_columns=raw["std_count_columns"],
            std_time_columns=raw["std_time_columns"],
            dx_columns=raw["dx_columns"],
            flag_year_pairs=pairs,
            continuous_columns=raw["continuous_columns"],
            age_bins=raw["age_bins"],
            random_state=raw.get("random_state", RANDOM_STATE),
            cv_n_splits=raw.get("cv_n_splits", 5),
            cv_n_repeats=raw.get("cv_n_repeats", 5),
            exclude_dx_columns=raw.get("exclude_dx_columns", False),
            inner_cv_n_splits=raw.get("inner_cv_n_splits", 5),
            threshold_min=raw.get("threshold_min", 0.05),
            threshold_max=raw.get("threshold_max", 0.95),
            threshold_step=raw.get("threshold_step", 0.01),
            threshold_strategy=raw.get("threshold_strategy", "recall60_mcc"),
            threshold_recall_min=raw.get("threshold_recall_min", 0.60),
        )
        for key, value in overrides.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg
