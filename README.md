# Used Phone Price Estimator (Problem Statement 9)

A transparent, dual-verified linear regression application for second-hand smartphone valuation built with **Python**, **NumPy**, **SciPy**, **Pandas**, **Plotly**, and **Streamlit**.

## Architecture

- **`src/contracts.py`**: Frozen typed dataclasses (`DataQualityReport`, `LoadedDataset`, `SolverResult`, `ComparisonReport`, `PredictionOutput`, `TrainingBundle`) decoupling core numerical math from the UI.
- **`src/data_loader.py`**: CSV ingestion, currency/unit sanitization, domain guardrails (`age >= 0`, `storage > 0`, `price > 0`), duplicate removal, Kaggle `used_device_data.csv` auto-adapter, and MAD outlier detection (`|0.6745 * (r - med) / MAD| > 3.5`).
- **`src/solvers/normal_eq.py`**: Method 1 closed-form Normal Equations `(XᵀX)β = Xᵀy` via `np.linalg.solve` with automatic rank/condition-number checks and `np.linalg.lstsq` SVD fallback.
- **`src/solvers/gradient_descent.py`**: Method 2 Z-score standardized Batch Gradient Descent with exact Lipschitz step size (`η = 0.9 / λ_max(ZᵀZ / n)`), divergence guard (`loss > 1e30` or non-finite), and exact algebraic unscaling back to raw INR units.
- **`src/solvers/robust_ridge.py`**: Bonus Method 3A (Huber IRLS with MAD scaling) and Bonus Method 3B (Standardized L2 Ridge Closed-Form & Gradient Descent, intercept unpenalized).
- **`src/comparator.py` & `src/pipeline.py`**: Quantitative agreement diagnostics, plain-English convexity explanations, 95% Student's *t* prediction intervals, negative-price clamping, and deal verdicts.
- **`app.py` & `src/ui/`**: 4-tab Streamlit + Plotly dashboard (`Estimate Price`, `Compare Two Methods`, `Visual Diagnostics & Stress Lab`, `Data & Quality`) with an enterprise dark-tech visual system inspired by Greyparrot AI.

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run streamlit run app.py --server.port 8501
```
