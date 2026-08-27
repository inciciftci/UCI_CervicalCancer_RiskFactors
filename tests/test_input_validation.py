from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit_app.utils.validation import validate_patient_input


def _base_row() -> dict:
    return {
        "Age": 30.0,
        "Num of pregnancies": 1.0,
        "Number of sexual partners": 2.0,
        "First sexual intercourse": 18.0,
        "Smokes": 1.0,
        "Smokes (years)": 10.0,
        "Smokes (packs/year)": 1.0,
        "Hormonal Contraceptives": 1.0,
        "Hormonal Contraceptives (years)": 4.0,
        "IUD": 1.0,
        "IUD (years)": 2.0,
        "STDs": 0.0,
        "STDs: Number of diagnosis": 0.0,
        "STDs: Time since first diagnosis": None,
        "STDs: Time since last diagnosis": None,
        "STDs:HIV": 0.0,
    }


def test_age_vs_first_sex_block():
    row = _base_row()
    row["Age"] = 18.0
    row["First sexual intercourse"] = 20.0
    result = validate_patient_input(row)
    assert result["errors"]


def test_smokes_no_with_positive_years_block():
    row = _base_row()
    row["Smokes"] = 0.0
    row["Smokes (years)"] = 5.0
    result = validate_patient_input(row)
    assert result["errors"]


def test_hormonal_no_with_positive_years_block():
    row = _base_row()
    row["Hormonal Contraceptives"] = 0.0
    row["Hormonal Contraceptives (years)"] = 3.0
    result = validate_patient_input(row)
    assert result["errors"]


def test_iud_no_with_positive_years_block():
    row = _base_row()
    row["IUD"] = 0.0
    row["IUD (years)"] = 2.0
    result = validate_patient_input(row)
    assert result["errors"]


def test_stds_no_with_positive_dx_count_block():
    row = _base_row()
    row["STDs"] = 0.0
    row["STDs: Number of diagnosis"] = 2.0
    result = validate_patient_input(row)
    assert result["errors"]


def test_stds_no_with_positive_subtype_block():
    row = _base_row()
    row["STDs"] = 0.0
    row["STDs:HIV"] = 1.0
    result = validate_patient_input(row)
    assert result["errors"]


def test_age_30_smokes_10_pass():
    row = _base_row()
    row["Age"] = 30.0
    row["Smokes (years)"] = 10.0
    result = validate_patient_input(row)
    assert not result["errors"]


def test_stds_no_and_std_time_missing_pass():
    row = _base_row()
    row["STDs"] = 0.0
    row["STDs: Number of diagnosis"] = 0.0
    row["STDs: Time since first diagnosis"] = None
    row["STDs: Time since last diagnosis"] = None
    result = validate_patient_input(row)
    assert not result["errors"]
