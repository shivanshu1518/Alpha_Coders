---
title: Used Phone Price Estimator (Problem Statement 9)
---

# Used Phone Price Estimator
Transparent, Dual-Verified Linear Regression Valuation

---

# Datasets & Sanitization Pipeline

- **Primary Indian Dataset (`data/sample_phones_india.csv`)**: 120 listings (`age_months`, `storage_gb`, `price_inr`, plus optional `condition_score` & `brand`)
- **Kaggle Adapter (`used_device_data.csv`)**: Maps `days_used / 30.44`, `internal_memory`, and `exp(normalized_used_price) * 90`
- **Sanitization**: Strips `₹`/`Rs.`/`GB` strings, drops NaNs & duplicates, rejects invalid domain rows (`age < 0`, `storage <= 0`, `price <= 0`)

---

# The Explicit Pricing Formula

$$\hat{y} = \beta_0 + \beta_1 \cdot \text{age\_months} + \beta_2 \cdot \text{storage\_gb}$$

- $\beta_0$: Base valuation intercept (₹)
- $\beta_1$: Monthly depreciation slope (₹ / month)
- $\beta_2$: Storage capacity premium (₹ / GB)

---

# Method 1: Closed-Form Normal Equations + SVD

- Solves $(X^\top X)\beta = X^\top y$ via `np.linalg.solve`
- Inspects `matrix_rank(X)` and `cond(X^T X)` before solving
- Automatically falls back to minimum-norm SVD (`np.linalg.lstsq`) when rank-deficient or $\kappa(X^\top X) > 10^{10}$

---

# Method 2: Standardized Batch Gradient Descent

- Z-score standardizes features (with zero-variance guard $\sigma < 10^{-12}$)
- Computes exact Lipschitz constant $L_{\max} = \lambda_{\max}(\frac{1}{n}Z^\top Z)$ and auto-safe step $\eta = 0.9 / L_{\max}$
- Algebraically unscales $\theta$ back to raw INR/month and INR/GB units

---

# Whether & Why They Agree

- Full-rank OLS loss $J(\beta)$ is **strictly convex** with a unique global minimum
- Clean data: both solvers match to machine precision ($< 10^{-7}$)
- Extreme price typos: both OLS solvers agree on the biased slope, whereas **Huber IRLS** resists outliers
- Near-collinearity: **L2 Ridge** restores conditioning so closed-form & GD agree again

---

# 10-Case Error-Handling Shield

1. Empty / corrupt CSV & missing columns (`DataLoadError` + column mapper)
2. Dirty currency/unit strings, NaNs, duplicates
3. Impossible domain values (`age < 0`, `storage <= 0`, `price <= 0`)
4. Underdetermined datasets ($n < p + 1 \rightarrow$ SVD fallback)
5. Exact interpolation ($n = 3, \text{df} = 0 \rightarrow$ 95% PI safely disabled)
6. Zero-variance features ($\sigma = 0 \rightarrow$ frozen slope + SVD)
7. Near-collinearity ($\kappa > 10^{10} \rightarrow$ SVD + Ridge advice)
8. Unscaled GD divergence (early abort at `loss > 1e30`)
9. MAD-flagged extreme outliers ($|z_{\text{MAD}}| > 3.5$)
10. Negative extrapolated prices (clamped to `₹0.00` + raw warning)

---

# Modular Architecture

```mermaid
flowchart LR
    CSV[CSV / Kaggle Adapter] --> DL[src/data_loader.py]
    DL --> M1[Normal Equations + SVD]
    DL --> M2[Standardized Lipschitz GD]
    DL --> M3[Huber IRLS & L2 Ridge]
    M1 --> CMP[src/comparator.py]
    M2 --> CMP
    CMP --> UI[Streamlit + Plotly 4-Tab UI]
```

---

# Live Prototype Demo

Run locally on `http://localhost:8501`:

```bash
uv run streamlit run app.py --server.port 8501
```
