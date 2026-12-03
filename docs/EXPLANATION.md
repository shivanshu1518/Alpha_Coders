# Mathematical & Engineering Explanation

## 1. Dual-Solver Equivalence via Strict Convexity

We model smartphone resale value in INR as:

$$\hat{y} = \beta_0 + \beta_1 \cdot \text{age\_months} + \beta_2 \cdot \text{storage\_gb}$$

Ordinary Least Squares minimizes:

$$J(\beta) = \frac{1}{2n}\|X\beta - y\|_2^2$$

Whenever the design matrix $X \in \mathbb{R}^{n \times (p+1)}$ has full column rank ($\operatorname{rank}(X) = p + 1$), $X^\top X$ is strictly positive definite, making $J(\beta)$ **strictly convex** with a **unique global minimum** $\beta^*$.

1. **Method 1 (Normal Equations + SVD Safety Net)** jumps directly to $\beta^*$ by solving $(X^\top X)\beta = X^\top y$ via `np.linalg.solve`. If $\operatorname{rank}(X) < p + 1$ or $\kappa(X^\top X) > 10^{10}$, it automatically routes to minimum-norm SVD (`np.linalg.lstsq`).
2. **Method 2 (Standardized Batch Gradient Descent)** standardizes each feature $z_{ij} = (x_{ij} - \mu_j)/\sigma_j$ (freezing any zero-variance slope at `0.0`), computes the exact Hessian smoothness constant $L_{\max} = \lambda_{\max}(\frac{1}{n}Z^\top Z)$, runs with auto-safe step size $\eta = 0.9 / L_{\max} < 2 / L_{\max}$, and algebraically unscales weights back to raw units:
   $$\beta_j = \frac{\theta_j}{\sigma_j}, \qquad \beta_0 = \theta_0 - \sum_{j=1}^p \beta_j \mu_j$$

Because both solvers minimize the exact same strictly convex objective, they converge to machine precision ($\max |\Delta\beta| < 10^{-7}$) on well-conditioned data.

## 2. Regime Diagnostics

- **Unscaled Gradient Descent Divergence**: Without standardization, age (`1–48`) and storage (`32–512`) stretch loss contours so badly that fixed `lr = 0.001` diverges past `1e30` within ~8 iterations.
- **Extreme Outliers**: Both OLS solvers minimize squared error and still agree tightly while pulling slopes toward typo prices; Bonus Huber IRLS downweights large residuals via MAD scaling (`1.4826 * MAD`, `k = 1.345`).
- **Collinearity / Zero Variance**: Triggers SVD fallback in Method 1; Bonus L2 Ridge ($\lambda = 1.0$, intercept unpenalized) slashes $\kappa$ back near `3.0`.
- **Negative Extrapolation**: Queries far beyond the training age domain (e.g., `84` months, `16` GB) clamp the headline price to `₹0.00` while surfacing the raw negative linear value and an Out-of-Range Extrapolation Warning.
