from __future__ import annotations

import time

import numpy as np

from src.contracts import SolverResult
from src.solvers.normal_eq import compute_regression_metrics, format_formula


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    standardize: bool = True,
    learning_rate: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> SolverResult:
    """Fit OLS via Batch Gradient Descent with Z-score scaling and Lipschitz auto-step."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape

    mu = X_arr.mean(axis=0)
    sigma = X_arr.std(axis=0, ddof=0)
    zero_var_mask = sigma < 1e-12
    sigma_safe = np.where(zero_var_mask, 1.0, sigma)

    if standardize:
        Z_feat = np.where(zero_var_mask, 0.0, (X_arr - mu) / sigma_safe)
    else:
        Z_feat = X_arr.copy()

    Z = np.column_stack([np.ones(n, dtype=float), Z_feat])
    rank = int(np.linalg.matrix_rank(Z))
    cond_x = float(np.linalg.cond(Z))
    hessian = (Z.T @ Z) / float(n)
    cond_xtx = float(np.linalg.cond(hessian))

    eigvals = np.linalg.eigvalsh(hessian)
    l_max = float(np.max(eigvals))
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
        if not np.all(np.isfinite(residuals)):
            diverged = True
            break

        mse_loss = float(np.mean(residuals**2))
        if not np.isfinite(mse_loss) or mse_loss > 1e30:
            diverged = True
            break

        loss_history.append(mse_loss)
        grad = (Z.T @ residuals) / float(n)
        if standardize and np.any(zero_var_mask):
            grad[1:] = np.where(zero_var_mask, 0.0, grad[1:])

        if not np.all(np.isfinite(grad)):
            diverged = True
            break

        if float(np.linalg.norm(grad, ord=2)) < tol:
            converged = True
            break

        theta_next = theta - lr_used * grad
        if not np.all(np.isfinite(theta_next)):
            diverged = True
            break
        theta = theta_next

    if diverged:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        zero_coefs = {name: 0.0 for name in feature_names}
        return SolverResult(
            method_name="Batch Gradient Descent",
            intercept=0.0,
            coefficients=zero_coefs,
            formula_str="DIVERGED (loss exceeded 1e30 or became non-finite)",
            rmse=float("inf"),
            mae=float("inf"),
            r2=float("-inf"),
            fit_time_ms=elapsed_ms,
            converged=False,
            diverged=True,
            iterations=iters_done,
            used_fallback=False,
            fallback_reason=(
                f"Gradient descent diverged at iteration {iters_done} "
                f"(lr={lr_used:.4g}, eta_max={eta_max:.4g}, standardize={standardize})."
            ),
            learning_rate_used=lr_used,
            eta_max=eta_max,
            cond_x=cond_x,
            cond_xtx=cond_xtx,
            rank=rank,
            loss_history=loss_history,
        )

    if standardize:
        raw_slopes = np.where(zero_var_mask, 0.0, theta[1:] / sigma_safe)
        intercept = float(theta[0] - np.sum(raw_slopes * mu))
    else:
        raw_slopes = theta[1:]
        intercept = float(theta[0])

    X_raw_design = np.column_stack([np.ones(n, dtype=float), X_arr])
    beta_raw = np.concatenate(([intercept], raw_slopes))
    y_pred = X_raw_design @ beta_raw
    rmse, mae, r2 = compute_regression_metrics(y_arr, y_pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    coef_dict = {name: float(raw_slopes[i]) for i, name in enumerate(feature_names)}
    fallback_reason = None
    if standardize and np.any(zero_var_mask):
        const_cols = [feature_names[i] for i, is_z in enumerate(zero_var_mask) if is_z]
        fallback_reason = (
            f"Zero-variance guard froze slope(s) at 0.0 for: {', '.join(const_cols)}."
        )

    return SolverResult(
        method_name="Batch Gradient Descent",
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
        used_fallback=bool(standardize and np.any(zero_var_mask)),
        fallback_reason=fallback_reason,
        learning_rate_used=lr_used,
        eta_max=eta_max,
        cond_x=cond_x,
        cond_xtx=cond_xtx,
        rank=rank,
        loss_history=loss_history,
    )
