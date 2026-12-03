from __future__ import annotations

from pathlib import Path

import numpy as np

from src.pipeline import predict_listing, train_and_compare

FIXTURES = Path("data/fixtures")


def test_tiny_2rows_underdetermined_fallback() -> None:
    bundle = train_and_compare(FIXTURES / "tiny_2rows.csv")
    assert bundle.method1.used_fallback is True
    pred = predict_listing(bundle, age_months=18.0, storage_gb=128.0)
    assert pred.pi_lower is None
    assert pred.pi_upper is None
    assert pred.pi_unavailable_reason is not None


def test_tiny_3rows_exact_interpolation_disables_pi() -> None:
    bundle = train_and_compare(FIXTURES / "tiny_3rows.csv")
    assert np.isclose(bundle.method1.r2, 1.0, atol=1e-6)
    pred = predict_listing(bundle, age_months=15.0, storage_gb=128.0)
    assert pred.pi_lower is None
    assert pred.pi_upper is None
    assert pred.pi_unavailable_reason is not None
    assert "4" in pred.pi_unavailable_reason or "df=0" in pred.pi_unavailable_reason


def test_zero_variance_storage_guardrail() -> None:
    bundle = train_and_compare(FIXTURES / "zero_variance_storage.csv")
    assert bundle.method1.used_fallback is True
    assert bundle.method2.coefficients["storage_gb"] == 0.0
    assert np.isfinite(bundle.method1.intercept)
    assert np.isfinite(bundle.method2.intercept)
    assert bundle.comparison.max_pred_diff < 1e-5


def test_negative_extrapolation_clamping_and_deal_verdicts() -> None:
    bundle = train_and_compare(FIXTURES / "clean_80.csv")
    extrap = predict_listing(bundle, age_months=84.0, storage_gb=16.0)
    assert extrap.raw_price_method1 < 0.0
    assert extrap.clamped_price_method1 == 0.0
    assert extrap.is_negative_clamped is True
    assert extrap.is_extrapolation is True

    good = predict_listing(bundle, age_months=18.0, storage_gb=128.0, asking_price=10000.0)
    assert good.deal_verdict == "Good Deal"
    over = predict_listing(bundle, age_months=18.0, storage_gb=128.0, asking_price=45000.0)
    assert over.deal_verdict == "Overpriced"
    fair = predict_listing(
        bundle,
        age_months=18.0,
        storage_gb=128.0,
        asking_price=good.clamped_price_method1,
    )
    assert fair.deal_verdict == "Fair Price"
    assert fair.pi_lower is not None and fair.pi_upper is not None
    assert fair.pi_lower < fair.raw_price_method1 < fair.pi_upper
