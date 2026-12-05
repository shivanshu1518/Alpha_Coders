from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from src.comparator import compare_solvers
from src.contracts import ComparisonReport, LoadedDataset, SolverResult
from src.solvers.gradient_descent import fit_gradient_descent
from src.solvers.normal_eq import fit_normal_equations


@dataclass(frozen=True)
class LogPercentageBundle:
    dataset: LoadedDataset
    log_feature_names: list[str]
    method1_log: SolverResult
    method2_log: SolverResult
    comparison_log: ComparisonReport
    learned_monthly_pct: float
    x_log_design_inv: np.ndarray | None
    s2_log: float | None
    dof: int


@dataclass(frozen=True)
class PercentagePrediction:
    compound_price: float
    learned_log_price_m1: float
    learned_log_price_m2: float
    retention_pct: float
    monthly_rate_pct: float
    pi_lower: float | None
    pi_upper: float | None
    pi_unavailable_reason: str | None


def _build_log_design_matrix(
    dataset: LoadedDataset,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    df = dataset.df
    cols: list[np.ndarray] = []
    names: list[str] = []

    for feat in dataset.feature_names:
        arr = df[feat].to_numpy(dtype=float)
        if feat in ("original_price_inr", "storage_gb"):
            cols.append(np.log(np.maximum(arr, 1e-6)))
            names.append(f"log_{feat}")
        else:
            cols.append(arr)
            names.append(feat)

    X_log = np.column_stack(cols)
    y_log = np.log(np.maximum(df[dataset.target_name].to_numpy(dtype=float), 1e-6))
    return X_log, names, y_log


def train_log_percentage_solvers(
    dataset: LoadedDataset,
    *,
    standardize: bool = True,
    learning_rate: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> LogPercentageBundle:
    """Fit Method 1 & Method 2 in log-price space to learn percentage depreciation."""
    X_log, log_names, y_log = _build_log_design_matrix(dataset)
    m1_log = fit_normal_equations(X_log, y_log, log_names)
    m2_log = fit_gradient_descent(
        X_log,
        y_log,
        log_names,
        standardize=standardize,
        learning_rate=learning_rate,
        max_iter=max_iter,
        tol=tol,
    )
    comp_log = compare_solvers(
        X_log,
        y_log,
        m1_log,
        m2_log,
        feature_names=log_names,
        outlier_count=len(dataset.quality.outlier_indices),
    )

    beta_age = m1_log.coefficients.get("age_months", -0.02)
    learned_pct = max(0.0, (1.0 - math.exp(beta_age)) * 100.0)

    n, p = X_log.shape
    dof = n - p - 1
    x_inv: np.ndarray | None = None
    s2_log: float | None = None
    if dof > 0 and not m1_log.used_fallback and (m1_log.cond_xtx or 0.0) <= 1e10:
        X_design = np.column_stack([np.ones(n, dtype=float), X_log])
        beta = np.array([m1_log.intercept] + [m1_log.coefficients[f] for f in log_names])
        residuals = y_log - X_design @ beta
        s2_log = float(np.sum(residuals**2) / float(dof))
        try:
            x_inv = np.linalg.inv(X_design.T @ X_design)
        except np.linalg.LinAlgError:
            x_inv = None

    return LogPercentageBundle(
        dataset=dataset,
        log_feature_names=log_names,
        method1_log=m1_log,
        method2_log=m2_log,
        comparison_log=comp_log,
        learned_monthly_pct=learned_pct,
        x_log_design_inv=x_inv,
        s2_log=s2_log,
        dof=dof,
    )


def predict_percentage_depreciation(
    log_bundle: LogPercentageBundle,
    *,
    age_months: float,
    storage_gb: float,
    original_price_inr: float | None,
    monthly_rate_pct: float = 2.0,
    extra_features: dict[str, float] | None = None,
) -> PercentagePrediction:
    """Predict resale price using compound %/month depreciation + log-OLS dual solvers."""
    df = log_bundle.dataset.df
    m1 = log_bundle.method1_log
    m2 = log_bundle.method2_log

    query_map: dict[str, float] = {
        "age_months": float(age_months),
        "log_storage_gb": math.log(max(float(storage_gb), 1e-6)),
    }
    if original_price_inr is not None and original_price_inr > 0:
        query_map["log_original_price_inr"] = math.log(float(original_price_inr))

    if extra_features:
        for k, v in extra_features.items():
            if k == "original_price_inr":
                query_map["log_original_price_inr"] = math.log(max(float(v), 1e-6))
            elif k == "storage_gb":
                query_map["log_storage_gb"] = math.log(max(float(v), 1e-6))
            else:
                query_map[k] = float(v)

    for lname in log_bundle.log_feature_names:
        if lname not in query_map:
            raw_col = lname.removeprefix("log_")
            if raw_col in df.columns:
                med = float(df[raw_col].median())
                query_map[lname] = (
                    math.log(max(med, 1e-6)) if lname.startswith("log_") else med
                )
            else:
                query_map[lname] = 0.0

    y_log_m1 = float(
        m1.intercept
        + sum(
            m1.coefficients.get(f, 0.0) * query_map.get(f, 0.0)
            for f in log_bundle.log_feature_names
        )
    )
    learned_m1 = max(0.0, math.exp(min(y_log_m1, 20.0)))

    if m2.diverged or not np.isfinite(m2.intercept):
        learned_m2 = float("nan")
    else:
        y_log_m2 = float(
            m2.intercept
            + sum(
                m2.coefficients.get(f, 0.0) * query_map.get(f, 0.0)
                for f in log_bundle.log_feature_names
            )
        )
        learned_m2 = max(0.0, math.exp(min(y_log_m2, 20.0)))

    rate = max(0.0, min(0.25, float(monthly_rate_pct) / 100.0))
    retention = (1.0 - rate) ** max(0.0, float(age_months))

    cond_factor = 1.0
    if extra_features and "condition_score" in extra_features:
        cond_factor = max(0.80, min(1.10, 1.0 + 0.015 * (extra_features["condition_score"] - 7.5)))

    if original_price_inr is not None and original_price_inr > 0:
        compound_price = max(0.0, float(original_price_inr) * retention * cond_factor)
    else:
        # Anchor at age=0 from the log-OLS model when no explicit MRP is provided
        y_log_age0 = y_log_m1 - m1.coefficients.get("age_months", 0.0) * float(age_months)
        base_at_zero = math.exp(min(y_log_age0, 20.0))
        compound_price = max(0.0, base_at_zero * retention)

    pi_lower: float | None = None
    pi_upper: float | None = None
    pi_reason: str | None = None
    if log_bundle.dof <= 0:
        pi_reason = (
            f"Need at least {len(log_bundle.log_feature_names) + 2} listings "
            "for confidence intervals."
        )
    elif log_bundle.x_log_design_inv is None or log_bundle.s2_log is None:
        pi_reason = "Prediction interval unavailable: log-design matrix is ill-conditioned."
    else:
        x_q = np.array(
            [1.0] + [query_map[f] for f in log_bundle.log_feature_names], dtype=float
        )
        lev = float(x_q @ log_bundle.x_log_design_inv @ x_q)
        se_log = float(np.sqrt(max(0.0, log_bundle.s2_log * (1.0 + lev))))
        t_crit = float(stats.t.ppf(0.975, df=log_bundle.dof))
        center_log = math.log(max(compound_price, 1e-6))
        pi_lower = float(math.exp(center_log - t_crit * se_log))
        pi_upper = float(math.exp(center_log + t_crit * se_log))

    return PercentagePrediction(
        compound_price=round(compound_price, 2),
        learned_log_price_m1=round(learned_m1, 2),
        learned_log_price_m2=round(learned_m2, 2) if np.isfinite(learned_m2) else float("nan"),
        retention_pct=retention * 100.0,
        monthly_rate_pct=float(monthly_rate_pct),
        pi_lower=pi_lower,
        pi_upper=pi_upper,
        pi_unavailable_reason=pi_reason,
    )
