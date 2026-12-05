from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.contracts import PredictionOutput, TrainingBundle
from src.ui.theme import PALETTE

_BASE_LAYOUT = dict(
    paper_bgcolor=PALETTE["surface"],
    plot_bgcolor=PALETTE["bg"],
    font=dict(color=PALETTE["text"], family="Inter, sans-serif"),
    margin=dict(l=40, r=25, t=76, b=42),
)


def build_valuation_gauge_figure(
    prediction: PredictionOutput,
    asking_price: float | None,
    *,
    adjusted_price: float | None = None,
    pi_lower_override: float | None = None,
    pi_upper_override: float | None = None,
) -> go.Figure:
    """Interactive horizontal interval & deal-position meter for Tab 1."""
    est = adjusted_price if adjusted_price is not None else prediction.clamped_price_method1
    if pi_lower_override is not None and pi_upper_override is not None:
        lo = max(0.0, pi_lower_override)
        hi = max(est, pi_upper_override)
    else:
        base_est = prediction.clamped_price_method1
        ratio = (est / base_est) if base_est > 1e-9 else 1.0
        lo = (
            max(0.0, prediction.pi_lower * ratio)
            if prediction.pi_lower is not None
            else max(0.0, est * 0.85)
        )
        hi = (
            max(est, prediction.pi_upper * ratio)
            if prediction.pi_upper is not None
            else max(1000.0, est * 1.15)
        )
    span_max = max(hi, asking_price or 0.0, est, 1000.0) * 1.15

    fig = go.Figure()

    # 95% PI range bar centered at y=0
    fig.add_trace(
        go.Bar(
            x=[max(hi - lo, 1.0)],
            y=[0.0],
            base=[lo],
            orientation="h",
            name="95% Prediction Band",
            marker=dict(
                color="rgba(139, 92, 246, 0.35)",
                line=dict(color=PALETTE["violet_bright"], width=1.5),
            ),
            width=0.34,
            hovertemplate="95% PI Band: ₹%{base:,.0f} – ₹" + f"{hi:,.0f}<extra></extra>",
        )
    )

    # Fair estimate marker + label cleanly above bar
    fig.add_trace(
        go.Scatter(
            x=[est],
            y=[0.0],
            mode="markers",
            name="Fair Estimate",
            marker=dict(
                size=15,
                color=PALETTE["lime"],
                symbol="diamond",
                line=dict(color="#09090D", width=2),
            ),
            hovertemplate=f"Fair Estimate: ₹{est:,.0f}<extra></extra>",
        )
    )
    fig.add_annotation(
        x=est,
        y=0.42,
        text=f"<b>Fair: ₹{est:,.0f}</b>",
        showarrow=False,
        font=dict(color=PALETTE["lime"], size=12),
        xanchor="center",
        yanchor="bottom",
    )

    if asking_price is not None and asking_price > 0:
        ask_color = (
            PALETTE["lime"]
            if prediction.deal_verdict == "Good Deal"
            else (
                PALETTE["crimson"]
                if prediction.deal_verdict == "Overpriced"
                else PALETTE["cyan"]
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[asking_price],
                y=[0.0],
                mode="markers",
                name="Seller Asking",
                marker=dict(
                    size=14,
                    color=ask_color,
                    symbol="circle",
                    line=dict(color="#FFFFFF", width=1.5),
                ),
                hovertemplate=f"Seller Asking: ₹{asking_price:,.0f}<extra></extra>",
            )
        )
        fig.add_annotation(
            x=asking_price,
            y=-0.42,
            text=f"<b>Asking: ₹{asking_price:,.0f}</b>",
            showarrow=False,
            font=dict(color=ask_color, size=12),
            xanchor="center",
            yanchor="top",
        )

    fig.update_layout(
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["bg"],
        font=dict(color=PALETTE["text"], family="Inter, sans-serif"),
        margin=dict(l=24, r=24, t=84, b=46),
        title=dict(
            text="Market Range & Asking Price Position",
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
        ),
        height=245,
        barmode="overlay",
        xaxis=dict(title="Price (₹)", range=[0, span_max], gridcolor=PALETTE["border"]),
        yaxis=dict(
            range=[-0.95, 0.95],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            x=0.0,
            xanchor="left",
        ),
    )
    return fig


def build_3d_regression_figure(
    bundle: TrainingBundle,
    query_age: float,
    query_storage: float,
    query_price: float,
) -> go.Figure:
    """Interactive 3D scatter of listings, fitted Method 1 plane, and queried phone."""
    df = bundle.dataset.df
    m1 = bundle.method1
    ages = df["age_months"].to_numpy(dtype=float)
    storages = df["storage_gb"].to_numpy(dtype=float)
    prices = df[bundle.dataset.target_name].to_numpy(dtype=float)

    outlier_set = set(bundle.dataset.quality.outlier_indices)
    is_out = np.array([i in outlier_set for i in range(len(df))], dtype=bool)

    fig = go.Figure()

    if np.any(~is_out):
        fig.add_trace(
            go.Scatter3d(
                x=ages[~is_out],
                y=storages[~is_out],
                z=prices[~is_out],
                mode="markers",
                name="Clean Listings",
                marker=dict(size=4.8, color=PALETTE["cyan"], opacity=0.82),
            )
        )

    if np.any(is_out):
        fig.add_trace(
            go.Scatter3d(
                x=ages[is_out],
                y=storages[is_out],
                z=prices[is_out],
                mode="markers",
                name="MAD Outliers",
                marker=dict(size=7, color=PALETTE["crimson"], symbol="diamond"),
            )
        )

    a_min, a_max = float(min(ages.min(), query_age)), float(max(ages.max(), query_age))
    s_min = float(min(storages.min(), query_storage))
    s_max = float(max(storages.max(), query_storage))
    a_grid = np.linspace(a_min, max(a_max, a_min + 1.0), 18)
    s_grid = np.linspace(s_min, max(s_max, s_min + 1.0), 18)
    A, S = np.meshgrid(a_grid, s_grid)

    extra_offset = 0.0
    for feat in bundle.dataset.feature_names:
        if feat not in ("age_months", "storage_gb"):
            extra_offset += m1.coefficients.get(feat, 0.0) * float(df[feat].median())

    Z_plane = (
        m1.intercept
        + m1.coefficients.get("age_months", 0.0) * A
        + m1.coefficients.get("storage_gb", 0.0) * S
        + extra_offset
    )

    fig.add_trace(
        go.Surface(
            x=A,
            y=S,
            z=Z_plane,
            name="Fitted OLS Plane",
            opacity=0.48,
            showscale=False,
            colorscale=[[0, "#4C1D95"], [1, PALETTE["lime"]]],
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[query_age],
            y=[query_storage],
            z=[query_price],
            mode="markers",
            name="Queried Phone",
            marker=dict(
                size=8.5,
                color=PALETTE["lime"],
                line=dict(color="#FFFFFF", width=2),
            ),
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title="3D Valuation Plane (Age × Storage → Price ₹)",
        height=440,
        scene=dict(
            xaxis_title="Age (months)",
            yaxis_title="Storage (GB)",
            zaxis_title="Price (₹)",
            bgcolor=PALETTE["bg"],
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    return fig


def build_gd_loss_figure(bundle: TrainingBundle) -> go.Figure:
    """Gradient Descent MSE loss curve on a logarithmic Y-axis with animation frames."""
    m2 = bundle.method2
    fig = go.Figure()
    history = m2.loss_history or []

    frames: list[go.Frame] = []
    if history:
        iters = list(range(1, len(history) + 1))
        safe_loss = [max(val, 1e-12) for val in history]
        color = PALETTE["crimson"] if m2.diverged else PALETTE["violet_bright"]
        label = "GD Loss (DIVERGED)" if m2.diverged else "Batch GD MSE Loss"
        fill_col = (
            "rgba(251, 113, 133, 0.12)"
            if m2.diverged
            else "rgba(167, 139, 250, 0.12)"
        )
        fig.add_trace(
            go.Scatter(
                x=iters,
                y=safe_loss,
                mode="lines+markers" if len(iters) <= 40 else "lines",
                name=label,
                line=dict(color=color, width=2.8),
                fill="tozeroy",
                fillcolor=fill_col,
            )
        )
        if len(iters) > 2:
            step_indices = np.unique(
                np.linspace(1, len(iters), min(18, len(iters)), dtype=int)
            )
            frames = [
                go.Frame(
                    data=[go.Scatter(x=iters[:k], y=safe_loss[:k])],
                    name=f"step_{k}",
                )
                for k in step_indices
            ]

    updatemenus = (
        [
            dict(
                type="buttons",
                showactive=False,
                x=0.0,
                y=1.15,
                xanchor="left",
                buttons=[
                    dict(
                        label="▶ Animate Descent",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 90, "redraw": False},
                                "fromcurrent": False,
                            },
                        ],
                    )
                ],
                bgcolor=PALETTE["surface_alt"],
                bordercolor=PALETTE["border"],
                font=dict(color=PALETTE["lime"], size=11),
            )
        ]
        if frames
        else []
    )

    fig.frames = frames
    fig.update_layout(
        **_BASE_LAYOUT,
        title=f"Gradient Descent Convergence ({m2.iterations} iters)",
        height=380,
        xaxis_title="Iteration",
        yaxis_title="MSE Loss (log scale)",
        yaxis_type="log",
        updatemenus=updatemenus,
    )
    fig.update_xaxes(gridcolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    return fig


def build_residual_scatter_figure(bundle: TrainingBundle) -> go.Figure:
    """Actual vs. Predicted scatter highlighting MAD-flagged outliers."""
    df = bundle.dataset.df
    X = df[bundle.dataset.feature_names].to_numpy(dtype=float)
    y_actual = df[bundle.dataset.target_name].to_numpy(dtype=float)
    m1 = bundle.method1
    beta = np.array([m1.intercept] + [m1.coefficients[f] for f in bundle.dataset.feature_names])
    X_design = np.column_stack([np.ones(len(X)), X])
    y_pred = X_design @ beta

    outlier_set = set(bundle.dataset.quality.outlier_indices)
    is_out = np.array([i in outlier_set for i in range(len(df))], dtype=bool)

    fig = go.Figure()
    if np.any(~is_out):
        fig.add_trace(
            go.Scatter(
                x=y_pred[~is_out],
                y=y_actual[~is_out],
                mode="markers",
                name="Inliers",
                marker=dict(color=PALETTE["cyan"], size=7.5, opacity=0.85),
            )
        )
    if np.any(is_out):
        fig.add_trace(
            go.Scatter(
                x=y_pred[is_out],
                y=y_actual[is_out],
                mode="markers",
                name="MAD Outliers (>3.5)",
                marker=dict(color=PALETTE["crimson"], size=11, symbol="x"),
            )
        )

    low = float(min(y_actual.min(), y_pred.min()))
    high = float(max(y_actual.max(), y_pred.max()))
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Ideal y = ŷ",
            line=dict(color=PALETTE["lime"], dash="dash", width=2.0),
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title="Actual vs. Predicted Price (Outlier Audit)",
        height=380,
        xaxis_title="Predicted Price (₹)",
        yaxis_title="Actual Price (₹)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    return fig


def build_slope_comparison_figure(bundle: TrainingBundle) -> go.Figure:
    """Grouped horizontal bar chart comparing slopes across active solvers."""
    features = [f for f in ("age_months", "storage_gb") if f in bundle.dataset.feature_names]
    if not features:
        features = bundle.dataset.feature_names[:2]

    solvers = [("Normal Eq / SVD", bundle.method1, PALETTE["lime"])]
    if not bundle.method2.diverged:
        solvers.append(("Batch GD", bundle.method2, PALETTE["violet_bright"]))
    if bundle.bonus_huber is not None:
        solvers.append(("Huber IRLS", bundle.bonus_huber, PALETTE["amber"]))
    if bundle.bonus_ridge_cf is not None:
        solvers.append(("L2 Ridge CF", bundle.bonus_ridge_cf, PALETTE["cyan"]))

    fig = go.Figure()
    for label, res, color in solvers:
        fig.add_trace(
            go.Bar(
                y=features,
                x=[res.coefficients.get(f, 0.0) for f in features],
                name=label,
                orientation="h",
                marker_color=color,
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="group",
        title="Learned Feature Slopes Across Solvers",
        height=380,
        xaxis_title="Slope Value (₹ per unit)",
        yaxis_title="Feature",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"], zeroline=True, zerolinecolor=PALETTE["muted"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    return fig
