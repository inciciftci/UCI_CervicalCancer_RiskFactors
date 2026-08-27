from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

STD_SUBTYPE_FEATURES = [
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
]

NEGATIVE_ALLOWED_ZERO_FIELDS = [
    "Age",
    "Num of pregnancies",
    "Number of sexual partners",
    "First sexual intercourse",
    "Smokes (years)",
    "Smokes (packs/year)",
    "Hormonal Contraceptives (years)",
    "IUD (years)",
    "STDs: Number of diagnosis",
    "STDs: Time since first diagnosis",
    "STDs: Time since last diagnosis",
]

SOFT_WARNING_FIELDS = {
    "First sexual intercourse": "İlk cinsel ilişki yaşı eğitim verisinin tipik aralığının dışında.",
    "Smokes (packs/year)": "Paket-yıl değeri eğitim verisinin tipik aralığının dışında.",
    "Number of sexual partners": "Cinsel partner sayısı eğitim verisinin tipik aralığının dışında.",
}

FIELD_ALIASES = {
    "Num of pregnancies": ["Num_of_pregnancies"],
    "Number of sexual partners": ["Number_of_sexual_partners"],
    "First sexual intercourse": ["First_sexual_intercourse"],
    "Smokes (years)": ["Smokes_years"],
    "Smokes (packs/year)": ["Smokes_packs_year"],
    "Hormonal Contraceptives (years)": ["Hormonal_Contraceptives_years"],
    "IUD (years)": ["IUD_years"],
    "STDs: Number of diagnosis": ["STDs_Number_of_diagnosis"],
    "STDs: Time since first diagnosis": ["STDs_Time_since_first_diagnosis"],
    "STDs: Time since last diagnosis": ["STDs_Time_since_last_diagnosis"],
}


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _get_value(raw_input: Mapping[str, object], feature: str) -> float | None:
    candidates = [feature] + FIELD_ALIASES.get(feature, [])
    for candidate in candidates:
        if candidate in raw_input:
            return _to_float(raw_input.get(candidate))
    return None


def _add_error(
    errors: list[str],
    field_errors: dict[str, list[str]],
    message: str,
    fields: list[str],
) -> None:
    errors.append(message)
    for field in fields:
        field_errors.setdefault(field, []).append(message)


def _is_yes(value: float | None) -> bool:
    return value is not None and value >= 0.5


def _is_no(value: float | None) -> bool:
    return value is not None and value < 0.5


def compute_observed_ranges(
    reference_df: pd.DataFrame,
    fields: list[str] | None = None,
    *,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> dict[str, dict[str, float]]:
    if fields is None:
        fields = list(reference_df.columns)
    ranges: dict[str, dict[str, float]] = {}
    for field in fields:
        if field not in reference_df.columns:
            continue
        series = pd.to_numeric(reference_df[field], errors="coerce").dropna()
        if series.empty:
            continue
        ranges[field] = {
            "q_low": float(series.quantile(lower_quantile)),
            "q_high": float(series.quantile(upper_quantile)),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    return ranges


def validate_patient_input(
    raw_input: Mapping[str, object],
    observed_ranges: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    field_errors: dict[str, list[str]] = {}

    age = _get_value(raw_input, "Age")
    first_sex = _get_value(raw_input, "First sexual intercourse")
    smokes = _get_value(raw_input, "Smokes")
    smokes_years = _get_value(raw_input, "Smokes (years)")
    hormonal = _get_value(raw_input, "Hormonal Contraceptives")
    hormonal_years = _get_value(raw_input, "Hormonal Contraceptives (years)")
    iud = _get_value(raw_input, "IUD")
    iud_years = _get_value(raw_input, "IUD (years)")
    stds = _get_value(raw_input, "STDs")
    std_dx_count = _get_value(raw_input, "STDs: Number of diagnosis")
    std_time_first = _get_value(raw_input, "STDs: Time since first diagnosis")
    std_time_last = _get_value(raw_input, "STDs: Time since last diagnosis")

    for field in NEGATIVE_ALLOWED_ZERO_FIELDS:
        value = _get_value(raw_input, field)
        if value is not None and value < 0:
            _add_error(
                errors,
                field_errors,
                f"'{field}' alanı negatif olamaz.",
                [field],
            )

    if age is not None and first_sex is not None and first_sex > age:
        _add_error(
            errors,
            field_errors,
            "İlk cinsel ilişki yaşı mevcut yaştan büyük olamaz.",
            ["First sexual intercourse", "Age"],
        )

    if _is_no(smokes) and smokes_years is not None and smokes_years > 0:
        _add_error(
            errors,
            field_errors,
            "Sigara kullanımı 'Hayır' iken sigara kullanım süresi 0'dan büyük olamaz.",
            ["Smokes", "Smokes (years)"],
        )
    if _is_no(hormonal) and hormonal_years is not None and hormonal_years > 0:
        _add_error(
            errors,
            field_errors,
            "Hormonal kontraseptif kullanımı 'Hayır' iken kullanım süresi 0'dan büyük olamaz.",
            ["Hormonal Contraceptives", "Hormonal Contraceptives (years)"],
        )
    if _is_no(iud) and iud_years is not None and iud_years > 0:
        _add_error(
            errors,
            field_errors,
            "RİA (IUD) kullanımı 'Hayır' iken kullanım süresi 0'dan büyük olamaz.",
            ["IUD", "IUD (years)"],
        )

    if age is not None and smokes_years is not None and smokes_years > age:
        _add_error(
            errors,
            field_errors,
            "Sigara kullanım süresi kişinin yaşından büyük olamaz.",
            ["Smokes (years)", "Age"],
        )
    if age is not None and hormonal_years is not None and hormonal_years > age:
        _add_error(
            errors,
            field_errors,
            "Hormonal kontraseptif kullanım süresi kişinin yaşından büyük olamaz.",
            ["Hormonal Contraceptives (years)", "Age"],
        )
    if age is not None and iud_years is not None and iud_years > age:
        _add_error(
            errors,
            field_errors,
            "RİA (IUD) kullanım süresi kişinin yaşından büyük olamaz.",
            ["IUD (years)", "Age"],
        )

    if _is_no(stds) and std_dx_count is not None and std_dx_count > 0:
        _add_error(
            errors,
            field_errors,
            "CYBH geçmişi 'Hayır' iken tanı sayısı 0'dan büyük olamaz.",
            ["STDs", "STDs: Number of diagnosis"],
        )

    if _is_no(stds):
        has_positive_subtype = any(
            _is_yes(_get_value(raw_input, subtype)) for subtype in STD_SUBTYPE_FEATURES
        )
        if has_positive_subtype:
            _add_error(
                errors,
                field_errors,
                "Genel CYBH bilgisi 'Hayır' iken alt CYBH tanılarından biri 'Evet' olamaz.",
                ["STDs"] + STD_SUBTYPE_FEATURES,
            )

    if std_dx_count is not None and std_dx_count == 0:
        if std_time_first is not None and std_time_first > 0:
            _add_error(
                errors,
                field_errors,
                "CYBH tanı sayısı 0 iken ilk tanı süresi 0'dan büyük olamaz.",
                ["STDs: Number of diagnosis", "STDs: Time since first diagnosis"],
            )
        if std_time_last is not None and std_time_last > 0:
            _add_error(
                errors,
                field_errors,
                "CYBH tanı sayısı 0 iken son tanı süresi 0'dan büyük olamaz.",
                ["STDs: Number of diagnosis", "STDs: Time since last diagnosis"],
            )

    if (
        std_dx_count is not None
        and std_dx_count > 0
        and std_time_first is not None
        and std_time_last is not None
        and std_time_first < std_time_last
    ):
        _add_error(
            errors,
            field_errors,
            "İlk tanıdan bu yana geçen süre, son tanıdan bu yana geçen süreden küçük olamaz.",
            ["STDs: Time since first diagnosis", "STDs: Time since last diagnosis"],
        )

    if observed_ranges:
        for field, warning_text in SOFT_WARNING_FIELDS.items():
            value = _get_value(raw_input, field)
            if value is None:
                continue
            field_range = observed_ranges.get(field)
            if field_range is None:
                continue
            low = field_range.get("q_low")
            high = field_range.get("q_high")
            if low is None or high is None:
                continue
            if value < float(low) or value > float(high):
                warnings.append(
                    f"{warning_text} Bu değer eğitim verisinde nadir görülen bir aralıkta olabilir."
                )

    return {
        "errors": errors,
        "warnings": warnings,
        "field_errors": field_errors,
    }


def validate_batch_inputs(
    raw_df: pd.DataFrame,
    observed_ranges: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    out = raw_df.copy()
    statuses: list[str] = []
    messages: list[str] = []
    for _, row in raw_df.iterrows():
        result = validate_patient_input(row.to_dict(), observed_ranges=observed_ranges)
        row_errors = result["errors"]
        row_warnings = result["warnings"]
        if row_errors:
            statuses.append("invalid")
            messages.append(" | ".join(row_errors))
        elif row_warnings:
            statuses.append("valid_with_warning")
            messages.append(" | ".join(row_warnings))
        else:
            statuses.append("valid")
            messages.append("")
    out["validation_status"] = statuses
    out["validation_messages"] = messages
    return out
