from __future__ import annotations

import time

import numpy as np

from src.contracts import SolverResult
from src.solvers.normal_eq import compute_regression_metrics, format_formula


def fit_huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    k: float = 1.345,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> SolverResult:
    """Fit Robust Huber Regression via Iteratively Reweighted Least Squares (MAD scale)."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n, _ = X_arr.shape
    X_design = np.column_stack([np.ones(n, dtype=float), X_arr])

    beta, *_ = np.linalg.lstsq(X_design, y_arr, rcond=None)
    converged = False
    iters_done = 0
    loss_history: list[float] = []

    for it in range(1, max_iter + 1):
        iters_done = it
        residuals = y_arr - X_design @ beta
        med = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - med)))
        scale = max(1.4826 * mad, 1e-6)
        u = residuals / scale
        abs_u = np.abs(u)

        huber_loss = float(
            np.mean(np.where(abs_u <= k, 0.5 * (u**2), k * (abs_u - 0.5 * k))) * (scale**2)
        )
        loss_history.append(huber_loss)

        weights = np.where(abs_u <= k, 1.0, k / np.maximum(abs_u, 1e-12))
        sqrt_w = np.sqrt(weights)
        beta_new, *_ = np.linalg.lstsq(
            X_design * sqrt_w[:, None], y_arr * sqrt_w, rcond=None
        )
        step_norm = float(np.linalg.norm(beta_new - beta, ord=2))
        beta = beta_new
        if step_norm < tol:
            converged = True
            break

    y_pred = X_design @ beta
    rmse, mae, r2 = compute_regression_metrics(y_arr, y_pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    intercept = float(beta[0])
    coef_dict = {name: float(beta[i + 1]) for i, name in enumerate(feature_names)}

    return SolverResult(
        method_name="Robust Huber (IRLS)",
        intercept=intercept,
        coefficients=coef_dict,
        formula_str=format_formula(intercept, coef_dict),
        rmse=rmse,
        mae=mae,
        r2=r2,
        fit_time_ms=elapsed_ms,
        converged=converged,
        diverged=False,
        iterations=iters_done,
        used_fallback=False,
        cond_x=float(np.linalg.cond(X_design)),
        cond_xtx=float(np.linalg.cond(X_design.T @ X_design)),
        rank=int(np.linalg.matrix_rank(X_design)),
        loss_history=loss_history,
    )


def fit_ridge_closed_form(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    lam: float = 1.0,
) -> SolverResult:
    """Fit Standardized L2 Ridge Regression (intercept unpenalized) in closed form."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape

    mu = X_arr.mean(axis=0)
    sigma = X_arr.std(axis=0, ddof=0)
    zero_var_mask = sigma < 1e-12
    sigma_safe = np.where(zero_var_mask, 1.0, sigma)
    Z_feat = np.where(zero_var_mask, 0.0, (X_arr - mu) / sigma_safe)
    Z = np.column_stack([np.ones(n, dtype=float), Z_feat])

    penalty_diag = np.diag([0.0] + [float(lam) if lam > 0 else 1.0 for _ in zero_var_mask])
    sys_mat = (Z.T @ Z) / float(n) + penalty_diag
    rhs = (Z.T @ y_arr) / float(n)
    try:
        theta = np.linalg.solve(sys_mat, rhs)
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(sys_mat, rhs, rcond=None)

    raw_slopes = np.where(zero_var_mask, 0.0, theta[1:] / sigma_safe)
    intercept = float(theta[0] - np.sum(raw_slopes * mu))
    X_design = np.column_stack([np.ones(n, dtype=float), X_arr])
    beta_raw = np.concatenate(([intercept], raw_slopes))
    y_pred = X_design @ beta_raw
    rmse, mae, r2 = compute_regression_metrics(y_arr, y_pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    coef_dict = {name: float(raw_slopes[i]) for i, name in enumerate(feature_names)}

    return SolverResult(
        method_name=f"L2 Ridge Closed-Form (λ={lam:g})",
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
        used_fallback=False,
        cond_x=float(np.linalg.cond(Z)),
        cond_xtx=float(np.linalg.cond(sys_mat)),
        rank=int(np.linalg.matrix_rank(sys_mat)),
    )


def fit_ridge_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    lam: float = 1.0,
    learning_rate: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-10,
) -> SolverResult:
    """Fit Standardized L2 Ridge Regression via Batch Gradient Descent."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape

    mu = X_arr.mean(axis=0)
    sigma = X_arr.std(axis=0, ddof=0)
    zero_var_mask = sigma < 1e-12
    sigma_safe = np.where(zero_var_mask, 1.0, sigma)
    Z_feat = np.where(zero_var_mask, 0.0, (X_arr - mu) / sigma_safe)
    Z = np.column_stack([np.ones(n, dtype=float), Z_feat])

    penalty_vec = np.array([0.0] + [0.0 if is_z else float(lam) for is_z in zero_var_mask])
    hessian = (Z.T @ Z) / float(n) + np.diag(penalty_vec)
    l_max = float(np.max(np.linalg.eigvalsh(hessian)))
    eta_max = float(2.0 / l_max) if l_max > 1e-15 else 1.0
    lr_used = float(0.9 / l_max) if learning_rate is None and l_max > 1e-15 else float(
        learning_rate if learning_rate is not None else 0.01
    )

    theta = np.zeros(p + 1, dtype=float)
    loss_history: list[float] = []
    converged = False
    diverged = False
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        residuals = Z @ theta - y_arr
        mse_part = float(np.mean(residuals**2))
        reg_part = float(np.sum(penalty_vec * (theta**2)))
        total_loss = mse_part + reg_part
        if not np.isfinite(total_loss) or total_loss > 1e30:
            diverged = True
            break
        loss_history.append(total_loss)

        grad = (Z.T @ residuals) / float(n) + penalty_vec * theta
        if np.any(zero_var_mask):
            grad[1:] = np.where(zero_var_mask, 0.0, grad[1:])
        if float(np.linalg.norm(grad, ord=2)) < tol:
            converged = True
            break
        theta = theta - lr_used * grad

    raw_slopes = np.where(zero_var_mask, 0.0, theta[1:] / sigma_safe)
    intercept = float(theta[0] - np.sum(raw_slopes * mu))
    X_design = np.column_stack([np.ones(n, dtype=float), X_arr])
    beta_raw = np.concatenate(([intercept], raw_slopes))
    y_pred = X_design @ beta_raw
    rmse, mae, r2 = compute_regression_metrics(y_arr, y_pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    coef_dict = {name: float(raw_slopes[i]) for i, name in enumerate(feature_names)}

    return SolverResult(
        method_name=f"L2 Ridge Gradient Descent (λ={lam:g})",
        intercept=intercept,
        coefficients=coef_dict,
        formula_str=format_formula(intercept, coef_dict),
        rmse=rmse,
        mae=mae,
        r2=r2,
        fit_time_ms=elapsed_ms,
        converged=converged,
        diverged=diverged,
        iterations=iters_done,
        used_fallback=False,
        learning_rate_used=lr_used,
        eta_max=eta_max,
        cond_x=float(np.linalg.cond(Z)),
        cond_xtx=float(np.linalg.cond(hessian)),
        rank=int(np.linalg.matrix_rank(hessian)),
        loss_history=loss_history,
    )
