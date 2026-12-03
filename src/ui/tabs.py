from __future__ import annotations

import pandas as pd
import streamlit as st

from src.contracts import PredictionOutput, TrainingBundle
from src.pipeline import predict_listing
from src.ui.charts import (
    build_3d_regression_figure,
    build_gd_loss_figure,
    build_residual_scatter_figure,
    build_slope_comparison_figure,
    build_valuation_gauge_figure,
)


def _status_badge_html(status: str) -> str:
    cls_map = {
        "AGREE": "gp-badge-agree",
        "PARTIAL_AGREE": "gp-badge-warn",
        "DISAGREE": "gp-badge-warn",
        "DIVERGED": "gp-badge-danger",
    }
    cls = cls_map.get(status, "gp-badge-info")
    return f"<span class='gp-badge {cls}'>{status}</span>"


def _fmt_inr(val: float) -> str:
    if val < 0:
        return f"-₹{abs(val):,.2f}"
    return f"₹{val:,.2f}"


def render_tabs(bundle: TrainingBundle, dataset_key: str) -> None:
    """Render the 4-tab Streamlit evaluation workspace."""
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Estimate Price",
            "Compare Two Methods",
            "Visual Diagnostics & Stress Lab",
            "Data & Quality",
        ]
    )

    with tab1:
        _render_estimate_tab(bundle)

    with tab2:
        _render_compare_tab(bundle)

    with tab3:
        _render_diagnostics_tab(bundle)

    with tab4:
        _render_data_tab(bundle, dataset_key)


def _render_estimate_tab(bundle: TrainingBundle) -> None:
    df = bundle.dataset.df
    st.subheader("Single-Phone Fair Valuation")

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Flagship · 12mo / 256GB", key="preset_flagship", use_container_width=True):
        st.session_state["pending_phone_preset"] = (12.0, 256.0, 35000.0)
        st.rerun()
    if p2.button("Mid-Range · 18mo / 128GB", key="preset_mid", use_container_width=True):
        st.session_state["pending_phone_preset"] = (18.0, 128.0, 22000.0)
        st.rerun()
    if p3.button("Budget · 36mo / 64GB", key="preset_budget", use_container_width=True):
        st.session_state["pending_phone_preset"] = (36.0, 64.0, 12000.0)
        st.rerun()
    if p4.button("Clamp Test · 84mo / 16GB", key="preset_clamp", use_container_width=True):
        st.session_state["pending_phone_preset"] = (84.0, 16.0, 5000.0)
        st.rerun()

    with st.form(key="estimate_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age_val = float(
                st.number_input(
                    "Phone Age (months)",
                    min_value=0.0,
                    max_value=240.0,
                    value=18.0,
                    step=1.0,
                    key="input_age",
                )
            )
        with c2:
            storage_val = float(
                st.number_input(
                    "Internal Storage (GB)",
                    min_value=1.0,
                    max_value=2048.0,
                    value=128.0,
                    step=16.0,
                    key="input_storage",
                )
            )
        with c3:
            asking_val = float(
                st.number_input(
                    "Seller Asking Price (₹, optional)",
                    min_value=0.0,
                    max_value=1000000.0,
                    value=22000.0,
                    step=500.0,
                    key="input_asking",
                )
            )

        extra_features: dict[str, float] = {}
        ext_cols = []
        if "condition_score" in bundle.dataset.feature_names:
            ext_cols.append("condition_score")
        brand_feats = [f for f in bundle.dataset.feature_names if f.startswith("brand_")]
        if ext_cols or brand_feats:
            ec1, ec2 = st.columns(2)
            if "condition_score" in bundle.dataset.feature_names:
                with ec1:
                    extra_features["condition_score"] = float(
                        st.slider(
                            "Condition Score (1–10)",
                            min_value=1.0,
                            max_value=10.0,
                            value=float(round(df["condition_score"].median(), 1)),
                            step=0.5,
                            key="input_condition",
                        )
                    )
            if brand_feats and "brand" in df.columns:
                brand_choices = sorted(df["brand"].astype(str).str.strip().unique().tolist())
                with ec2:
                    selected_brand = st.selectbox(
                        "Device Brand",
                        options=brand_choices,
                        index=0,
                        key="input_brand",
                    )
                selected_slug = "".join(
                    ch.lower() if ch.isalnum() else "_" for ch in selected_brand
                ).strip("_")
                while "__" in selected_slug:
                    selected_slug = selected_slug.replace("__", "_")
                target_col = f"brand_{selected_slug}"
                for bf in brand_feats:
                    extra_features[bf] = 1.0 if bf == target_col else 0.0

        submitted = st.form_submit_button("Estimate Fair Price", type="primary")

    prediction: PredictionOutput = predict_listing(
        bundle,
        age_months=age_val,
        storage_gb=storage_val,
        extra_features=extra_features or None,
        asking_price=asking_val if asking_val > 0 else None,
    )
    if submitted:
        st.toast(
            f"Estimated fair price: {_fmt_inr(prediction.clamped_price_method1)}",
            icon="✅",
        )
    st.session_state["last_query"] = (
        age_val,
        storage_val,
        prediction.clamped_price_method1,
    )

    query_parts = [f"Age: {age_val:g} mo", f"Storage: {storage_val:g} GB"]
    if "condition_score" in extra_features:
        query_parts.append(f"Condition: {extra_features['condition_score']:g}/10")
    if brand_feats and "input_brand" in st.session_state:
        query_parts.append(f"Brand: {st.session_state['input_brand']}")
    if asking_val > 0:
        query_parts.append(f"Asking: {_fmt_inr(asking_val)}")
    st.caption("Evaluated listing -> " + " · ".join(query_parts))

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="gp-card-lime">
                <div class="gp-label">Method 1 · Normal Eq / SVD</div>
                <div class="gp-value gp-value-lime">
                    {_fmt_inr(prediction.clamped_price_method1)}
                </div>
                <div style="color:#9CA3AF;font-size:0.8rem;margin-top:0.3rem;">
                    Raw linear output: {_fmt_inr(prediction.raw_price_method1)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        m2_display = (
            "DIVERGED"
            if bundle.method2.diverged
            else _fmt_inr(prediction.clamped_price_method2)
        )
        m2_sub = (
            "Exceeded stability threshold"
            if bundle.method2.diverged
            else f"Raw linear output: {_fmt_inr(prediction.raw_price_method2)}"
        )
        st.markdown(
            f"""
            <div class="gp-card-violet">
                <div class="gp-label">Method 2 · Batch Gradient Descent</div>
                <div class="gp-value gp-value-violet">{m2_display}</div>
                <div style="color:#9CA3AF;font-size:0.8rem;margin-top:0.3rem;">
                    {m2_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        verdict_html = ""
        if prediction.deal_verdict:
            v_cls = (
                "gp-badge-agree"
                if prediction.deal_verdict == "Good Deal"
                else (
                    "gp-badge-danger"
                    if prediction.deal_verdict == "Overpriced"
                    else "gp-badge-info"
                )
            )
            verdict_html = f"<span class='gp-badge {v_cls}'>{prediction.deal_verdict}</span>"
        gap_str = (
            "N/A (GD diverged)"
            if bundle.method2.diverged
            else _fmt_inr(prediction.prediction_gap)
        )
        asking_delta_html = ""
        if asking_val > 0:
            diff = asking_val - prediction.clamped_price_method1
            rel_word = "above" if diff > 0 else "below"
            asking_delta_html = f" · Asking is {_fmt_inr(abs(diff))} {rel_word} estimate"
        st.markdown(
            f"""
            <div class="gp-card">
                <div class="gp-label">Solver Agreement & Verdict</div>
                <div style="margin:0.35rem 0;">
                    {_status_badge_html(bundle.comparison.status)} &nbsp; {verdict_html}
                </div>
                <div style="color:#94A3B8;font-size:0.8rem;">
                    Prediction gap: {gap_str}{asking_delta_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.plotly_chart(
        build_valuation_gauge_figure(
            prediction,
            asking_val if asking_val > 0 else None,
        ),
        use_container_width=True,
    )

    m1 = bundle.method1
    age_contrib = m1.coefficients.get("age_months", 0.0) * age_val
    stor_contrib = m1.coefficients.get("storage_gb", 0.0) * storage_val
    other_contrib = prediction.raw_price_method1 - m1.intercept - age_contrib - stor_contrib
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Base Value (β₀)", _fmt_inr(m1.intercept))
    b2.metric("Age Depreciation", _fmt_inr(age_contrib))
    b3.metric("Storage Premium", _fmt_inr(stor_contrib))
    b4.metric("Extended Adjustment", _fmt_inr(other_contrib))

    if prediction.pi_lower is not None and prediction.pi_upper is not None:
        st.info(
            f"**95% Prediction Interval:** {_fmt_inr(prediction.pi_lower)} to "
            f"{_fmt_inr(prediction.pi_upper)} (exact Student's t critical value, "
            f"df = {len(df) - len(bundle.dataset.feature_names) - 1})."
        )
    elif prediction.pi_unavailable_reason:
        st.warning(prediction.pi_unavailable_reason)

    for warn in prediction.warnings:
        st.warning(warn)

    with st.expander("Batch CSV Valuation (Optional)"):
        batch_file = st.file_uploader(
            "Upload CSV with age_months & storage_gb columns",
            type=["csv"],
            key="batch_predict_uploader",
        )
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                if {"age_months", "storage_gb"}.issubset(batch_df.columns):
                    preds = [
                        predict_listing(
                            bundle,
                            float(row["age_months"]),
                            float(row["storage_gb"]),
                        )
                        for _, row in batch_df.iterrows()
                    ]
                    out_df = batch_df.copy()
                    out_df["estimated_price_m1_inr"] = [
                        round(p.clamped_price_method1, 2) for p in preds
                    ]
                    out_df["estimated_price_m2_inr"] = [
                        None if bundle.method2.diverged else round(p.clamped_price_method2, 2)
                        for p in preds
                    ]
                    st.dataframe(out_df, use_container_width=True)
                    st.download_button(
                        "Download Valuations CSV",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="phone_valuations.csv",
                        mime="text/csv",
                        key="download_batch_csv",
                    )
                else:
                    st.error("Batch CSV must contain `age_months` and `storage_gb` columns.")
            except Exception as exc:
                st.error(f"Could not process batch CSV: {exc}")


def _render_compare_tab(bundle: TrainingBundle) -> None:
    m1 = bundle.method1
    m2 = bundle.method2
    comp = bundle.comparison

    st.subheader("Dual-Solver Formula Comparison & Convexity Analysis")
    st.markdown(
        f"{_status_badge_html(comp.status)} &nbsp; **{comp.summary_headline}**",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Method 1 · Closed-Form Normal Equations**")
        st.markdown(f"<div class='gp-formula'>{m1.formula_str}</div>", unsafe_allow_html=True)
        if m1.used_fallback and m1.fallback_reason:
            st.warning(f"SVD Fallback Active: {m1.fallback_reason}")
    with col_b:
        st.markdown("**Method 2 · Standardized Batch Gradient Descent**")
        st.markdown(
            f"<div class='gp-formula gp-formula-violet'>{m2.formula_str}</div>",
            unsafe_allow_html=True,
        )
        if m2.diverged and m2.fallback_reason:
            st.error(m2.fallback_reason)
            if st.button("Restore Auto-Safe Learning Rate", key="restore_safe_lr_btn"):
                st.session_state["pending_stress"] = "reset"
                st.rerun()

    coef_rows = [
        {
            "Term": "intercept (β₀)",
            "Method 1 (NE/SVD)": m1.intercept,
            "Method 2 (GD)": None if m2.diverged else m2.intercept,
            "|NE - GD|": None if m2.diverged else abs(m1.intercept - m2.intercept),
        }
    ]
    for feat in bundle.dataset.feature_names:
        v1 = m1.coefficients.get(feat, 0.0)
        v2 = None if m2.diverged else m2.coefficients.get(feat, 0.0)
        coef_rows.append(
            {
                "Term": feat,
                "Method 1 (NE/SVD)": v1,
                "Method 2 (GD)": v2,
                "|NE - GD|": None if v2 is None else abs(v1 - v2),
            }
        )
    st.markdown("**Coefficient Comparison**")
    st.dataframe(pd.DataFrame(coef_rows), use_container_width=True, hide_index=True)

    metrics_rows = [
        {
            "Solver": m1.method_name,
            "RMSE (₹)": m1.rmse,
            "MAE (₹)": m1.mae,
            "R²": m1.r2,
            "Iterations": m1.iterations,
            "cond(XᵀX)": m1.cond_xtx,
            "Rank": m1.rank,
        },
        {
            "Solver": m2.method_name,
            "RMSE (₹)": None if m2.diverged else m2.rmse,
            "MAE (₹)": None if m2.diverged else m2.mae,
            "R²": None if m2.diverged else m2.r2,
            "Iterations": m2.iterations,
            "cond(XᵀX)": m2.cond_xtx,
            "Rank": m2.rank,
        },
    ]
    if bundle.bonus_huber is not None:
        h = bundle.bonus_huber
        metrics_rows.append(
            {
                "Solver": h.method_name,
                "RMSE (₹)": h.rmse,
                "MAE (₹)": h.mae,
                "R²": h.r2,
                "Iterations": h.iterations,
                "cond(XᵀX)": h.cond_xtx,
                "Rank": h.rank,
            }
        )
    if bundle.bonus_ridge_cf is not None:
        rc = bundle.bonus_ridge_cf
        metrics_rows.append(
            {
                "Solver": rc.method_name,
                "RMSE (₹)": rc.rmse,
                "MAE (₹)": rc.mae,
                "R²": rc.r2,
                "Iterations": rc.iterations,
                "cond(XᵀX)": rc.cond_xtx,
                "Rank": rc.rank,
            }
        )

    st.markdown("**Solver Fit & Conditioning Matrix**")
    st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

    st.markdown("**Whether & Why They Agree**")
    for bullet in comp.explanation_bullets:
        st.markdown(f"- {bullet}")


def _render_diagnostics_tab(bundle: TrainingBundle) -> None:
    st.subheader("Visual Diagnostics & Break-It-Live Stress Lab")
    st.caption(
        "Trigger real numerical failure modes with one click to inspect guardrails "
        "and solver behavior."
    )

    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("Disable Feature Scaling", key="stress_no_scale"):
        st.session_state["pending_stress"] = "no_scale"
        st.rerun()
    if b2.button("Set Unsafe LR (0.001)", key="stress_unsafe_lr"):
        st.session_state["pending_stress"] = "unsafe_lr"
        st.rerun()
    if b3.button("Inject 3 Typo Outliers", key="stress_outliers"):
        st.session_state["pending_stress"] = "outliers"
        st.rerun()
    if b4.button("Load Near-Collinear", key="stress_collinear"):
        st.session_state["pending_stress"] = "collinear"
        st.rerun()
    if b5.button("Reset Clean Defaults", key="stress_reset"):
        st.session_state["pending_stress"] = "reset"
        st.rerun()

    q_age, q_storage, q_price = st.session_state.get(
        "last_query",
        (18.0, 128.0, float(bundle.dataset.df[bundle.dataset.target_name].median())),
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            build_3d_regression_figure(bundle, q_age, q_storage, q_price),
            use_container_width=True,
        )
        st.plotly_chart(
            build_residual_scatter_figure(bundle),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            build_gd_loss_figure(bundle),
            use_container_width=True,
        )
        st.plotly_chart(
            build_slope_comparison_figure(bundle),
            use_container_width=True,
        )


def _render_data_tab(bundle: TrainingBundle, dataset_key: str) -> None:
    q = bundle.dataset.quality
    st.subheader("Data Quality Audit & Live Record Injection")
    st.caption(q.source_note)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Raw Rows", q.raw_row_count)
    m2.metric("Valid Rows", q.valid_row_count)
    m3.metric("Dropped NaNs", q.dropped_nan_rows)
    m4.metric("Rejected Domain", q.dropped_invalid_domain_rows)
    m5.metric("Duplicates Removed", q.dropped_duplicate_rows)
    m6.metric("MAD Outliers", len(q.outlier_indices))

    if q.warnings:
        with st.expander("Ingestion & Domain Audit Warnings", expanded=True):
            for w in q.warnings:
                st.warning(w)

    st.markdown("**Sanitized Training Dataset**")
    st.dataframe(bundle.dataset.df, use_container_width=True, height=280)

    st.markdown("**Add Phone Record Live (Appends & Retrains Immediately)**")
    with st.form(key="add_record_form"):
        r1, r2, r3 = st.columns(3)
        new_age = float(
            r1.number_input(
                "Age (months)", min_value=0.0, max_value=120.0, value=12.0, key="add_age"
            )
        )
        new_storage = float(
            r2.number_input(
                "Storage (GB)", min_value=1.0, max_value=2048.0, value=128.0, key="add_storage"
            )
        )
        new_price = float(
            r3.number_input(
                "Sale Price (₹)", min_value=1.0, max_value=500000.0, value=28500.0, key="add_price"
            )
        )
        submitted = st.form_submit_button("Append Record & Retrain")
        if submitted:
            records = st.session_state.setdefault("extra_records", {}).get(dataset_key, [])
            records.append(
                {
                    "age_months": new_age,
                    "storage_gb": new_storage,
                    "price_inr": new_price,
                }
            )
            st.session_state["extra_records"][dataset_key] = records
            st.rerun()
