from __future__ import annotations

from typing import Literal

import numpy as np

from src.contracts import ComparisonReport, SolverResult


def _coef_vector(res: SolverResult, feature_names: list[str]) -> np.ndarray:
    return np.array(
        [res.intercept] + [res.coefficients.get(name, 0.0) for name in feature_names],
        dtype=float,
    )


def compare_solvers(
    X: np.ndarray,
    y: np.ndarray,
    m1: SolverResult,
    m2: SolverResult,
    *,
    feature_names: list[str] | None = None,
    outlier_count: int = 0,
    huber_result: SolverResult | None = None,
) -> ComparisonReport:
    """Quantitatively compare Method 1 and Method 2 and explain whether/why they agree."""
    X_arr = np.asarray(X, dtype=float)
    _ = y
    names = feature_names or list(m1.coefficients.keys())

    if m2.diverged or not np.isfinite(m2.intercept):
        eta_max_str = f"{m2.eta_max:.4g}" if m2.eta_max is not None else "2 / L_max"
        lr_str = f"{m2.learning_rate_used:.4g}" if m2.learning_rate_used is not None else "N/A"
        bullets = [
            f"Method 2 (Batch Gradient Descent) diverged at iteration {m2.iterations} "
            f"(loss exceeded 1e30 or became non-finite) using learning rate η = {lr_str}.",
            f"Stability threshold for this feature space is η_max = {eta_max_str}. "
            "Without Z-score standardization, age (1–48 months) and storage (32–512 GB) create "
            "steeply elongated loss contours where even small fixed learning rates overshoot.",
            "Method 1 (Normal Equations / SVD) remains intact because closed-form projection "
            "does not depend on step size or feature scaling.",
            "Action: Enable 'Standardize Features' and 'Auto Learning Rate (0.9 / L_max)' "
            "to restore machine-precision agreement.",
        ]
        return ComparisonReport(
            status="DIVERGED",
            max_coef_diff=float("inf"),
            rel_coef_diff=float("inf"),
            max_pred_diff=float("inf"),
            rmse_diff=float("inf"),
            summary_headline="Method 2 diverged; Method 1 remains valid.",
            explanation_bullets=bullets,
            diagnostics={
                "diverged": True,
                "iterations_m2": m2.iterations,
                "cond_xtx_m1": float(m1.cond_xtx or 0.0),
                "used_fallback_m1": m1.used_fallback,
                "outlier_count": outlier_count,
            },
        )

    b1 = _coef_vector(m1, names)
    b2 = _coef_vector(m2, names)
    abs_diff = np.abs(b1 - b2)
    max_coef_diff = float(np.max(abs_diff))
    rel_coef_diff = float(np.max(abs_diff / np.maximum(np.abs(b1), 1e-12)))

    X_design = np.column_stack([np.ones(len(X_arr), dtype=float), X_arr])
    y1 = X_design @ b1
    y2 = X_design @ b2
    max_pred_diff = float(np.max(np.abs(y1 - y2)))
    rmse_diff = float(abs(m1.rmse - m2.rmse))

    cond_xtx_m1 = float(m1.cond_xtx or 0.0)
    status: Literal["AGREE", "PARTIAL_AGREE", "DISAGREE", "DIVERGED"]
    if m1.used_fallback and max_coef_diff > 1e-4:
        status = "PARTIAL_AGREE" if max_pred_diff < 1e-3 else "DISAGREE"
    elif max_coef_diff < 1e-5 and max_pred_diff < 1e-4:
        status = "AGREE"
    elif max_pred_diff < 1.0 or rel_coef_diff < 1e-2:
        status = "PARTIAL_AGREE"
    else:
        status = "DISAGREE"

    bullets: list[str] = []
    if status == "AGREE":
        headline = (
            f"Exact Convex Agreement: Normal Equations and Gradient Descent match to "
            f"max |Δβ| = {max_coef_diff:.2e} (max prediction gap ₹{max_pred_diff:.2e})."
        )
        bullets.append(
            "Both methods minimize the exact same Ordinary Least Squares objective "
            "J(β) = (1 / 2n) ||Xβ − y||²."
        )
        bullets.append(
            f"Because the design matrix has full column rank (rank = {m1.rank}, "
            f"cond(XᵀX) = {cond_xtx_m1:.2e} ≤ 1e10), J(β) is strictly convex with a unique "
            "global minimum β*."
        )
        bullets.append(
            f"Method 1 jumped directly to β* via linear system solve; Method 2 standardized "
            f"features, took Lipschitz auto-steps (η = {m2.learning_rate_used:.4f}, "
            f"{m2.iterations} iterations), and algebraically unscaled weights back to "
            "identical raw units."
        )
    elif m1.used_fallback:
        headline = (
            f"Ill-Conditioned / Rank-Deficient Regime ({status}): predictions match within "
            f"₹{max_pred_diff:,.2f} while individual slopes differ "
            f"(max |Δβ| = {max_coef_diff:,.2f})."
        )
        bullets.append(
            f"Fallback triggered: {m1.fallback_reason}. When features are constant, collinear, "
            "or n < p + 1, infinitely many parameter vectors achieve the same training loss."
        )
        bullets.append(
            "Method 1 routed to minimum-norm SVD least squares (np.linalg.lstsq), while Method 2 "
            "froze zero-variance slopes at 0.0 or converged along the null-space ridge."
        )
        bullets.append(
            "Training-span predictions still match closely, but individual attribute slopes cannot "
            "be uniquely separated without more independent data or L2 Ridge regularization."
        )
    else:
        headline = (
            f"Partial/Incomplete Convergence ({status}): max |Δβ| = {max_coef_diff:,.4f}, "
            f"max prediction gap ₹{max_pred_diff:,.2f}."
        )
        bullets.append(
            f"Method 2 stopped after {m2.iterations} iterations (converged={m2.converged}) "
            f"with learning rate η = {m2.learning_rate_used:.4g}."
        )
        bullets.append(
            "Increase max_iter or enable Feature Standardization + Lipschitz Auto-LR so Gradient "
            "Descent reaches the exact unique OLS global minimum."
        )

    if outlier_count > 0:
        age_ols = m1.coefficients.get("age_months", 0.0)
        msg = (
            f"Shared OLS Outlier Bias Warning: {outlier_count} extreme price outlier(s) were "
            "detected (MAD modified Z-score > 3.5). Because both Normal Equations and Gradient "
            "Descent minimize squared error, both agree tightly while getting pulled equally "
            f"(age slope = ₹{age_ols:,.2f}/mo)."
        )
        if huber_result is not None:
            age_huber = huber_result.coefficients.get("age_months", 0.0)
            msg += (
                f" Bonus Robust Huber IRLS downweights those outliers and estimates "
                f"₹{age_huber:,.2f}/mo instead."
            )
        bullets.append(msg)

    return ComparisonReport(
        status=status,
        max_coef_diff=max_coef_diff,
        rel_coef_diff=rel_coef_diff,
        max_pred_diff=max_pred_diff,
        rmse_diff=rmse_diff,
        summary_headline=headline,
        explanation_bullets=bullets,
        diagnostics={
            "diverged": False,
            "iterations_m2": m2.iterations,
            "converged_m2": m2.converged,
            "cond_xtx_m1": cond_xtx_m1,
            "used_fallback_m1": m1.used_fallback,
            "rank_m1": int(m1.rank or 0),
            "outlier_count": outlier_count,
        },
    )
