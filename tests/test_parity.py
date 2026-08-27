"""Legacy parity tests — see test_pipeline.py for Biopsy-target tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PipelineConfig
from src.pipeline import run_parity_check


@pytest.fixture
def parity_config():
    return PipelineConfig.from_yaml(mode="parity")


def test_parity_row_count(parity_config):
    result = run_parity_check(parity_config)
    assert result["n_rows"] == 856


def test_parity_no_missing(parity_config):
    result = run_parity_check(parity_config)
    assert result["X"].isna().sum().sum() == 0
