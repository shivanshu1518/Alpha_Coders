from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
from scipy import stats

from src.comparator import compare_solvers
from src.contracts import PredictionOutput, SolverResult, TrainingBundle
from src.data_loader import load_dataset
from src.solvers.gradient_descent import fit_gradient_descent
from src.solvers.normal_eq import fit_normal_equations
from src.solvers.robust_ridge import (
    fit_huber_irls,
    fit_ridge_closed_form,
    fit_ridge_gradient_descent,
)


def train_and_compare(
    source: str | Path | bytes | IO[bytes] | IO[str] | pd.DataFrame,
    *,
    column_mapping: dict[str, str] | None = None,
    include_extended: bool = False,
    exclude_outliers: bool = False,
    standardize: bool = True,
    learning_rate: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-9,
    run_bonus: bool = True,
    ridge_lambda: float = 1.0,
) -> TrainingBundle:
    """Load dataset, train Method 1 & Method 2 (+ optional Bonus solvers), and compare."""
    dataset = load_dataset(
        source,
        column_mapping=column_mapping,
        include_extended=include_extended,
        exclude_outliers=exclude_outliers,
    )
    X = dataset.df[dataset.feature_names].to_numpy(dtype=float)
    y = dataset.df[dataset.target_name].to_numpy(dtype=float)

    method1 = fit_normal_equations(X, y, dataset.feature_names)
    method2 = fit_gradient_descent(
        X,
        y,
        dataset.feature_names,
        standardize=standardize,
        learning_rate=learning_rate,
        max_iter=max_iter,
        tol=tol,
    )

    bonus_huber: SolverResult | None = None
    bonus_ridge_cf: SolverResult | None = None
    bonus_ridge_gd: SolverResult | None = None
    if run_bonus:
        bonus_huber = fit_huber_irls(X, y, dataset.feature_names)
        bonus_ridge_cf = fit_ridge_closed_form(X, y, dataset.feature_names, lam=ridge_lambda)
        bonus_ridge_gd = fit_ridge_gradient_descent(
            X, y, dataset.feature_names, lam=ridge_lambda
        )

    comparison = compare_solvers(
        X,
        y,
        method1,
        method2,
        feature_names=dataset.feature_names,
        outlier_count=len(dataset.quality.outlier_indices),
        huber_result=bonus_huber,
    )

    return TrainingBundle(
        dataset=dataset,
        method1=method1,
        method2=method2,
        comparison=comparison,
        bonus_huber=bonus_huber,
        bonus_ridge_cf=bonus_ridge_cf,
        bonus_ridge_gd=bonus_ridge_gd,
    )


def _predict_single(
    result: SolverResult, query: dict[str, float], feature_names: list[str]
) -> float:
    return float(
        result.intercept
        + sum(result.coefficients.get(feat, 0.0) * query.get(feat, 0.0) for feat in feature_names)
    )


def predict_listing(
    bundle: TrainingBundle,
    age_months: float,
    storage_gb: float,
    extra_features: dict[str, float] | None = None,
    asking_price: float | None = None,
) -> PredictionOutput:
    """Predict resale price using both solvers, 95% PI, clamping, and deal verdict."""
    df = bundle.dataset.df
    feature_names = bundle.dataset.feature_names
    m1 = bundle.method1
    m2 = bundle.method2

    query: dict[str, float] = {
        "age_months": float(age_months),
        "storage_gb": float(storage_gb),
    }
    if extra_features:
        for key, val in extra_features.items():
            query[key] = float(val)
    for feat in feature_names:
        if feat not in query:
            query[feat] = float(df[feat].median()) if feat in df.columns else 0.0

    raw_m1 = _predict_single(m1, query, feature_names)
    clamped_m1 = max(0.0, raw_m1)

    if m2.diverged or not np.isfinite(m2.intercept):
        raw_m2 = float("nan")
        clamped_m2 = 0.0
        prediction_gap = float("nan")
    else:
        raw_m2 = _predict_single(m2, query, feature_names)
        clamped_m2 = max(0.0, raw_m2)
        prediction_gap = abs(raw_m1 - raw_m2)

    warnings: list[str] = []
    age_min = float(df["age_months"].min())
    age_max = float(df["age_months"].max())
    stor_min = float(df["storage_gb"].min())
    stor_max = float(df["storage_gb"].max())
    is_extrapolation = bool(
        age_months < age_min
        or age_months > age_max
        or storage_gb < stor_min
        or storage_gb > stor_max
    )
    if is_extrapolation:
        warnings.append(
            f"Out-of-Range Extrapolation Warning: query (age={age_months:g} mo, "
            f"storage={storage_gb:g} GB) lies outside training span "
            f"(age [{age_min:g}, {age_max:g}], storage [{stor_min:g}, {stor_max:g}])."
        )

    is_negative_clamped = bool(
        raw_m1 < 0.0 or (not m2.diverged and np.isfinite(raw_m2) and raw_m2 < 0.0)
    )
    if is_negative_clamped:
        warnings.append(
            f"Negative Extrapolation Clamped: raw linear model output was "
            f"₹{raw_m1:,.2f}; display estimate clamped to ₹0.00."
        )

    if m2.diverged:
        warnings.append(
            "Method 2 (Batch GD) diverged during training; using Method 1 for headline price."
        )

    # Exact 95% Prediction Interval via Student's t critical value
    n = len(df)
    p = len(feature_names)
    dof = n - p - 1
    pi_lower: float | None = None
    pi_upper: float | None = None
    pi_unavailable_reason: str | None = None

    if dof <= 0:
        pi_unavailable_reason = (
            f"Need at least {p + 2} listings for confidence intervals (currently n={n}, df={dof})."
        )
    elif m1.used_fallback or (m1.cond_xtx is not None and m1.cond_xtx > 1e10):
        pi_unavailable_reason = (
            "95% prediction interval unavailable: design matrix is rank-deficient "
            "or ill-conditioned."
        )
    else:
        X_feat = df[feature_names].to_numpy(dtype=float)
        y_arr = df[bundle.dataset.target_name].to_numpy(dtype=float)
        X_design = np.column_stack([np.ones(n, dtype=float), X_feat])
        beta = np.array([m1.intercept] + [m1.coefficients[f] for f in feature_names], dtype=float)
        residuals = y_arr - X_design @ beta
        s2 = float(np.sum(residuals**2) / float(dof))
        x_q = np.array([1.0] + [query[f] for f in feature_names], dtype=float)
        try:
            xtx_inv = np.linalg.inv(X_design.T @ X_design)
            leverage_term = float(x_q @ xtx_inv @ x_q)
            se_pred = float(np.sqrt(max(0.0, s2 * (1.0 + leverage_term))))
            t_crit = float(stats.t.ppf(0.975, df=dof))
            half_width = t_crit * se_pred
            pi_lower = float(raw_m1 - half_width)
            pi_upper = float(raw_m1 + half_width)
        except np.linalg.LinAlgError:
            pi_unavailable_reason = (
                "95% prediction interval unavailable: (X^T X) inversion failed."
            )

    deal_verdict: str | None = None
    if asking_price is not None and asking_price > 0.0:
        threshold = 0.5 * m1.rmse
        if asking_price < clamped_m1 - threshold:
            deal_verdict = "Good Deal"
        elif asking_price > clamped_m1 + threshold:
            deal_verdict = "Overpriced"
        else:
            deal_verdict = "Fair Price"

    return PredictionOutput(
        raw_price_method1=raw_m1,
        clamped_price_method1=clamped_m1,
        raw_price_method2=raw_m2,
        clamped_price_method2=clamped_m2,
        prediction_gap=prediction_gap,
        pi_lower=pi_lower,
        pi_upper=pi_upper,
        pi_unavailable_reason=pi_unavailable_reason,
        is_extrapolation=is_extrapolation,
        is_negative_clamped=is_negative_clamped,
        warnings=warnings,
        deal_verdict=deal_verdict,
    )
