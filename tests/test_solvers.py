from __future__ import annotations

from pathlib import Path

import numpy as np

from src.pipeline import train_and_compare

FIXTURES = Path("data/fixtures")


def test_clean_80_dual_solver_exact_agreement() -> None:
    bundle = train_and_compare(FIXTURES / "clean_80.csv")
    assert bundle.method1.converged is True
    assert bundle.method1.used_fallback is False
    assert bundle.method2.converged is True
    assert bundle.method2.diverged is False
    assert bundle.method1.r2 > 0.95
    assert bundle.method2.r2 > 0.95
    assert bundle.comparison.status == "AGREE"
    assert bundle.comparison.max_coef_diff < 1e-7
    assert bundle.comparison.max_pred_diff < 1e-6


def test_unscaled_gd_diverges_cleanly_at_lr_0001() -> None:
    bundle = train_and_compare(
        FIXTURES / "clean_80.csv",
        standardize=False,
        learning_rate=0.001,
        max_iter=500,
    )
    assert bundle.method1.converged is True
    assert bundle.method2.diverged is True
    assert bundle.method2.converged is False
    assert bundle.comparison.status == "DIVERGED"


def test_extreme_outliers_ols_vs_huber_irls() -> None:
    bundle = train_and_compare(FIXTURES / "extreme_outliers.csv")
    assert len(bundle.dataset.quality.outlier_indices) == 3
    assert bundle.comparison.status == "AGREE"
    assert bundle.bonus_huber is not None
    huber_age = bundle.bonus_huber.coefficients["age_months"]
    assert abs(huber_age - (-420.0)) / 420.0 < 0.10


def test_near_collinear_ridge_agreement_and_conditioning() -> None:
    bundle = train_and_compare(FIXTURES / "near_collinear.csv", ridge_lambda=1.0)
    assert bundle.method1.used_fallback is True
    assert bundle.bonus_ridge_cf is not None
    assert bundle.bonus_ridge_gd is not None
    assert bundle.bonus_ridge_cf.cond_xtx is not None
    assert bundle.bonus_ridge_cf.cond_xtx < 10.0

    rc = bundle.bonus_ridge_cf
    rg = bundle.bonus_ridge_gd
    diffs = [abs(rc.intercept - rg.intercept)] + [
        abs(rc.coefficients[f] - rg.coefficients[f]) for f in bundle.dataset.feature_names
    ]
    assert float(np.max(diffs)) < 1e-8
