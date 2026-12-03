from __future__ import annotations

import time

import numpy as np

from src.contracts import SolverResult


def format_formula(intercept: float, coefficients: dict[str, float]) -> str:
    """Format a human-readable linear pricing equation in raw units."""
    parts = [f"Price = ₹{intercept:,.2f}"]
    for feat, coef in coefficients.items():
        sign = "+" if coef >= 0 else "-"
        parts.append(f" {sign} ₹{abs(coef):,.2f} × {feat}")
    return "".join(parts)


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    """Return (rmse, mae, r2) with safe zero-variance target handling."""
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        r2 = 1.0 if ss_res < 1e-12 else 0.0
    else:
        r2 = float(1.0 - ss_res / ss_tot)
    return rmse, mae, r2


def fit_normal_equations(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
) -> SolverResult:
    """Fit OLS via closed-form Normal Equations with automatic SVD fallback."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape
    X_design = np.column_stack([np.ones(n, dtype=float), X_arr])

    rank = int(np.linalg.matrix_rank(X_design))
    cond_x = float(np.linalg.cond(X_design))
    xtx = X_design.T @ X_design
    cond_xtx = float(np.linalg.cond(xtx))

    used_fallback = False
    fallback_reasons: list[str] = []

    if n < p + 1:
        used_fallback = True
        fallback_reasons.append(f"Underdetermined system (n={n} < p+1={p + 1})")
    elif rank < p + 1:
        used_fallback = True
        fallback_reasons.append(f"Rank-deficient design matrix (rank={rank} < {p + 1})")
    if not np.isfinite(cond_xtx) or cond_xtx > 1e10:
        used_fallback = True
        fallback_reasons.append(
            f"Ill-conditioned X^T X (cond={cond_xtx:.2e} > 1e10)"
        )

    if used_fallback:
        beta, *_ = np.linalg.lstsq(X_design, y_arr, rcond=None)
    else:
        try:
            beta = np.linalg.solve(xtx, X_design.T @ y_arr)
        except np.linalg.LinAlgError as exc:
            used_fallback = True
            fallback_reasons.append(f"np.linalg.solve raised LinAlgError ({exc})")
            beta, *_ = np.linalg.lstsq(X_design, y_arr, rcond=None)

    y_pred = X_design @ beta
    rmse, mae, r2 = compute_regression_metrics(y_arr, y_pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    intercept = float(beta[0])
    coef_dict = {name: float(beta[i + 1]) for i, name in enumerate(feature_names)}
    method_label = (
        "Normal Equations (SVD Fallback)" if used_fallback else "Normal Equations (Closed-Form)"
    )

    return SolverResult(
        method_name=method_label,
        intercept=intercept,
        coefficients=coef_dict,
        formula_str=format_formula(intercept, coef_dict),
        rmse=rmse,
        mae=mae,
        r2=r2,
        fit_time_ms=elapsed_ms,
        converged=True,
        diverged=False,
        iterations=1,
        used_fallback=used_fallback,
        fallback_reason="; ".join(fallback_reasons) if fallback_reasons else None,
        cond_x=cond_x,
        cond_xtx=cond_xtx,
        rank=rank,
    )
