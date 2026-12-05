from __future__ import annotations

import pytest

from src.data_loader import load_dataset
from src.percentage_model import (
    predict_percentage_depreciation,
    train_log_percentage_solvers,
)


def test_log_percentage_dual_solvers_agree_on_576_catalog() -> None:
    dataset = load_dataset("data/sample_phones_india.csv", include_extended=True)
    log_bundle = train_log_percentage_solvers(dataset)
    assert log_bundle.comparison_log.status == "AGREE"
    assert log_bundle.comparison_log.max_coef_diff < 1e-6
    assert log_bundle.method1_log.r2 > 0.95
    assert 1.0 <= log_bundle.learned_monthly_pct <= 3.0


def test_nokia_keypad_phone_does_not_drop_to_zero_in_three_months() -> None:
    dataset = load_dataset("data/sample_phones_india.csv", include_extended=True)
    log_bundle = train_log_percentage_solvers(dataset)

    nokia_3m = predict_percentage_depreciation(
        log_bundle,
        age_months=3.0,
        storage_gb=1.0,
        original_price_inr=2499.0,
        monthly_rate_pct=2.0,
    )
    # 2499 * (0.98^3) = 2352.04
    assert nokia_3m.compound_price == pytest.approx(2499.0 * (0.98**3), rel=1e-3)
    assert nokia_3m.compound_price > 2000.0
    assert nokia_3m.learned_log_price_m1 > 1000.0
    assert nokia_3m.pi_lower is not None and nokia_3m.pi_upper is not None
    assert 0.0 < nokia_3m.pi_lower < nokia_3m.compound_price < nokia_3m.pi_upper

    nokia_24m = predict_percentage_depreciation(
        log_bundle,
        age_months=24.0,
        storage_gb=1.0,
        original_price_inr=2499.0,
        monthly_rate_pct=2.0,
    )
    assert nokia_24m.compound_price == pytest.approx(2499.0 * (0.98**24), rel=1e-3)
    assert nokia_24m.compound_price > 1400.0
