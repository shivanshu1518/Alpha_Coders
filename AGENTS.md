# PROJECT CONTEXT: Used Phone Price Estimator (Problem Statement 9)

## 1. Mission & Evaluation Rubric
Build a working, rock-solid Python + Streamlit application that:
1. Reads historical used-phone sales (`age_months`, `storage_gb`, `price_inr`; optional extra columns in Extended Mode).
2. Learns an explicit linear pricing formula: `Price = beta_0 + beta_1 * age_months + beta_2 * storage_gb`.
3. Computes this formula in TWO distinct ways from scratch using NumPy:
   - Method 1 (Closed-Form): Normal Equations `(X^T X) beta = X^T y` solved via `np.linalg.solve`, with automatic SVD fallback (`np.linalg.lstsq`) if rank-deficient or `cond(X^T X) > 1e10`.
   - Method 2 (Iterative): Batch Gradient Descent on Z-score standardized features with exact Lipschitz auto-learning-rate (`eta = 0.9 / lambda_max(Z^T Z / n)`) and exact algebraic unscaling back to raw units (months, GB, INR).
   - Optional Bonus Method 3: Robust Huber Regression (IRLS) and L2 Ridge Regression for outlier/collinearity stress comparison.
4. Compares both formulas quantitatively (`max_coef_diff`, `rel_coef_diff`, `max_pred_diff`, RMSE, R^2, condition number) and generates a clear plain-English explanation of WHETHER and WHY they agree or disagree.
5. Handles every edge case gracefully without crashing (empty/corrupt CSV, NaNs, dirty currency strings, negative inputs, `n < 3`, `n = 3` `df=0`, zero-variance feature, near-collinearity, unscaled GD divergence, extreme outliers, negative extrapolated price clamped to 0 with warning).

## 2. Tech Stack & Pinned Conventions
- Python 3.12+, managed via `uv` (`uv run pytest`, `uv run streamlit run app.py`).
- Core math: `numpy`, `scipy` (for exact t-critical 95% prediction intervals), `pandas`. NO `scikit-learn` inside `src/solvers/`.
- UI: `streamlit` (>= 1.65), `plotly`. Design reference: `https://www.greyparrot.ai/` aesthetic while preserving simple, clear usability.
- Tests: `pytest` + `streamlit.testing.v1.AppTest`.

## 3. Contracts & File Boundaries
- OBEY `src/contracts.py` EXACTLY. Never rename dataclasses, fields, or function signatures.
- NEVER invent external APIs, deprecated Streamlit arguments, or column names not in `src/contracts.py`.
