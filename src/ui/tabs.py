from __future__ import annotations

import pandas as pd
import streamlit as st

from src.catalog import (
    build_model_catalog_table,
    get_model_labels,
    lookup_model_profile,
)
from src.contracts import PredictionOutput, TrainingBundle
from src.inspection import (
    BODY_DELTAS,
    FUNCTIONAL_FAULTS,
    SCREEN_DELTAS,
    WARRANTY_DELTAS,
    DeviceInspection,
    evaluate_cashify_inspection,
)
from src.percentage_model import (
    LogPercentageBundle,
    predict_percentage_depreciation,
)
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


def render_tabs(
    bundle: TrainingBundle,
    dataset_key: str,
    *,
    pricing_mode: str = "Percentage Depreciation (%/month · Recommended)",
    monthly_dep_pct: float = 2.0,
    log_bundle: LogPercentageBundle | None = None,
) -> None:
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
        _render_estimate_tab(
            bundle,
            pricing_mode=pricing_mode,
            monthly_dep_pct=monthly_dep_pct,
            log_bundle=log_bundle,
        )

    with tab2:
        _render_compare_tab(bundle)

    with tab3:
        _render_diagnostics_tab(bundle)

    with tab4:
        _render_data_tab(bundle, dataset_key)


def _render_estimate_tab(
    bundle: TrainingBundle,
    *,
    pricing_mode: str = "Percentage Depreciation (%/month · Recommended)",
    monthly_dep_pct: float = 2.0,
    log_bundle: LogPercentageBundle | None = None,
) -> None:
    df = bundle.dataset.df
    st.subheader("Single-Phone Fair Valuation")

    p1, p2, p3, p4, p5 = st.columns(5)
    if p1.button("Flagship · 12mo / 256GB", key="preset_flagship", use_container_width=True):
        st.session_state["pending_phone_preset"] = (
            12.0,
            256.0,
            65000.0,
            89900.0,
            "Custom / All Models",
            "Apple",
            8.0,
        )
        st.rerun()
    if p2.button("Mid-Range · 18mo / 128GB", key="preset_mid", use_container_width=True):
        st.session_state["pending_phone_preset"] = (
            18.0,
            128.0,
            25000.0,
            39999.0,
            "Custom / All Models",
            "OnePlus",
            8.0,
        )
        st.rerun()
    if p3.button("Budget · 36mo / 64GB", key="preset_budget", use_container_width=True):
        st.session_state["pending_phone_preset"] = (
            36.0,
            64.0,
            8500.0,
            17999.0,
            "Custom / All Models",
            "Xiaomi",
            4.0,
        )
        st.rerun()
    if p4.button("Nokia Keypad · 3mo / ₹2.5K", key="preset_nokia", use_container_width=True):
        st.session_state["pending_phone_preset"] = (
            3.0,
            1.0,
            2200.0,
            2499.0,
            "Nokia · Nokia 110 4G (Keypad)"
            if "Nokia · Nokia 110 4G (Keypad)" in get_model_labels(df)
            else "Custom / All Models",
            "Nokia",
            1.0,
        )
        st.rerun()
    if p5.button("Clamp Test · 84mo / 16GB", key="preset_clamp", use_container_width=True):
        st.session_state["pending_phone_preset"] = (
            84.0,
            16.0,
            5000.0,
            15999.0,
            "Custom / All Models",
            "Xiaomi",
            4.0,
        )
        st.rerun()

    model_labels = get_model_labels(df)
    selected_model = "Custom / All Models"
    model_profile: dict[str, object] | None = None
    if model_labels:
        selected_model = st.selectbox(
            f"Phone Model Catalog ({len(df)} Listings · {len(model_labels)} Models)",
            options=["Custom / All Models", *model_labels],
            index=0,
            key="select_phone_model",
        )
        if selected_model != st.session_state.get("_synced_phone_model"):
            st.session_state["_synced_phone_model"] = selected_model
            if selected_model != "Custom / All Models":
                prof = lookup_model_profile(df, selected_model)
                if prof is not None:
                    if prof["original_price_inr"] is not None:
                        st.session_state["input_orig_mrp"] = float(prof["original_price_inr"])
                    if prof["ram_gb"] is not None:
                        st.session_state["input_ram"] = float(prof["ram_gb"])
                    if prof["storage_options"]:
                        st.session_state["input_storage"] = float(prof["storage_options"][0])
                    st.session_state["input_brand"] = str(prof["brand"])
                    st.session_state["input_asking"] = float(
                        round(float(prof["avg_resale_inr"]) / 100.0) * 100.0
                    )
        if selected_model != "Custom / All Models":
            model_profile = lookup_model_profile(df, selected_model)
            if model_profile is not None:
                mrp_val = model_profile["original_price_inr"]
                mrp_str = _fmt_inr(float(mrp_val)) if mrp_val is not None else "N/A"
                avg_str = _fmt_inr(float(model_profile["avg_resale_inr"]))
                ram_str = f"{model_profile['ram_gb']} GB" if model_profile["ram_gb"] else "N/A"
                yr_str = str(model_profile["release_year"] or "N/A")
                cnt_str = str(model_profile["listing_count"])
                st.caption(
                    f"Catalog specs -> Original Launch Price: {mrp_str} · "
                    f"Avg Market Resale: {avg_str} · RAM: {ram_str} · "
                    f"Year: {yr_str} · Sample Size: {cnt_str} listings"
                )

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
        brand_feats = [f for f in bundle.dataset.feature_names if f.startswith("brand_")]
        has_mrp = "original_price_inr" in bundle.dataset.feature_names
        has_ram = "ram_gb" in bundle.dataset.feature_names
        has_cond = "condition_score" in bundle.dataset.feature_names
        has_brand = bool(brand_feats and "brand" in df.columns)

        if has_mrp or has_ram or has_cond or has_brand:
            ec1, ec2, ec3, ec4 = st.columns(4)
            if has_mrp:
                with ec1:
                    extra_features["original_price_inr"] = float(
                        st.number_input(
                            "Original Launch Price (MRP ₹)",
                            min_value=500.0,
                            max_value=500000.0,
                            value=float(round(df["original_price_inr"].median(), 0)),
                            step=100.0,
                            key="input_orig_mrp",
                        )
                    )
            if has_ram:
                with ec2:
                    extra_features["ram_gb"] = float(
                        st.number_input(
                            "RAM (GB)",
                            min_value=0.0,
                            max_value=32.0,
                            value=float(round(df["ram_gb"].median(), 0)),
                            step=1.0,
                            key="input_ram",
                        )
                    )
            if has_cond:
                with ec3:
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
            if has_brand:
                brand_choices = sorted(df["brand"].astype(str).str.strip().unique().tolist())
                with ec4:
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

        with st.expander(
            "Cashify-Style 7-Point Device Inspection (Screen, Body, Battery, Warranty & Faults)",
            expanded=True,
        ):
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                powers_on = st.checkbox(
                    "Phone Powers On Normally",
                    value=True,
                    key="insp_powers_on",
                )
                screen_cond = st.selectbox(
                    "Screen & Display",
                    options=list(SCREEN_DELTAS.keys()),
                    index=0,
                    key="insp_screen",
                )
            with ic2:
                body_cond = st.selectbox(
                    "Body & Frame Condition",
                    options=list(BODY_DELTAS.keys()),
                    index=0,
                    key="insp_body",
                )
                battery_pct = int(
                    st.slider(
                        "Battery Health (%)",
                        min_value=50,
                        max_value=100,
                        value=85,
                        step=1,
                        key="insp_battery",
                    )
                )
            with ic3:
                warranty_status = st.selectbox(
                    "Warranty & Invoice",
                    options=list(WARRANTY_DELTAS.keys()),
                    index=2,
                    key="insp_warranty",
                )
                ac1, ac2 = st.columns(2)
                has_box = ac1.checkbox("Original Box", value=False, key="insp_box")
                has_charger = ac2.checkbox("Fast Charger", value=False, key="insp_charger")

            fault_labels = {v[0]: k for k, v in FUNCTIONAL_FAULTS.items()}
            selected_fault_labels = st.multiselect(
                "Functional / Hardware Issues (leave empty if all work)",
                options=list(fault_labels.keys()),
                default=[],
                key="insp_faults",
            )
            selected_faults = tuple(fault_labels[lbl] for lbl in selected_fault_labels)

        submitted = st.form_submit_button("Estimate Fair Price", type="primary")

    prediction: PredictionOutput = predict_listing(
        bundle,
        age_months=age_val,
        storage_gb=storage_val,
        extra_features=extra_features or None,
        asking_price=asking_val if asking_val > 0 else None,
    )
    use_pct_mode = pricing_mode.startswith("Percentage") and log_bundle is not None
    orig_mrp_val = extra_features.get("original_price_inr")
    pct_pred = (
        predict_percentage_depreciation(
            log_bundle,
            age_months=age_val,
            storage_gb=storage_val,
            original_price_inr=orig_mrp_val,
            monthly_rate_pct=monthly_dep_pct,
            extra_features=extra_features or None,
        )
        if use_pct_mode and log_bundle is not None
        else None
    )

    base_for_inspection = (
        pct_pred.compound_price
        if pct_pred is not None
        else prediction.clamped_price_method1
    )

    inspection = DeviceInspection(
        powers_on=powers_on,
        screen_condition=screen_cond,
        body_condition=body_cond,
        battery_health_pct=battery_pct,
        warranty_status=warranty_status,
        has_original_box=has_box,
        has_original_charger=has_charger,
        faults=selected_faults,
    )
    breakdown = evaluate_cashify_inspection(base_for_inspection, inspection)
    adjusted_verdict: str | None = None
    if asking_val > 0:
        if pct_pred is not None:
            thresh = max(150.0, 0.08 * breakdown.adjusted_price_inr)
        else:
            thresh = 0.5 * bundle.method1.rmse
        if asking_val < breakdown.adjusted_price_inr - thresh:
            adjusted_verdict = "Good Deal"
        elif asking_val > breakdown.adjusted_price_inr + thresh:
            adjusted_verdict = "Overpriced"
        else:
            adjusted_verdict = "Fair Price"

    if submitted:
        st.toast(
            f"Adjusted resale quote: {_fmt_inr(breakdown.adjusted_price_inr)} "
            f"({breakdown.device_grade})",
            icon="✅",
        )
    st.session_state["last_query"] = (
        age_val,
        storage_val,
        breakdown.adjusted_price_inr,
    )

    mode_tag = (
        f"Mode: {monthly_dep_pct:.2f}%/mo Compound"
        if pct_pred is not None
        else "Mode: Flat Linear OLS"
    )
    query_parts = [
        mode_tag,
        f"Age: {age_val:g} mo",
        f"Storage: {storage_val:g} GB",
        f"Grade: {breakdown.device_grade}",
    ]
    if "condition_score" in extra_features:
        query_parts.append(f"Condition: {extra_features['condition_score']:g}/10")
    if brand_feats and "input_brand" in st.session_state:
        query_parts.append(f"Brand: {st.session_state['input_brand']}")
    if asking_val > 0:
        query_parts.append(f"Asking: {_fmt_inr(asking_val)}")
    st.caption("Evaluated listing -> " + " · ".join(query_parts))

    k1, k2, k3 = st.columns(3)
    with k1:
        base_label = (
            f"Base ({monthly_dep_pct:.2f}%/mo · {pct_pred.retention_pct:.1f}% left)"
            if pct_pred is not None
            else "Base OLS (M1)"
        )
        st.markdown(
            f"""
            <div class="gp-card-lime">
                <div class="gp-label">Cashify-Style Resale Quote</div>
                <div class="gp-value gp-value-lime">
                    {_fmt_inr(breakdown.adjusted_price_inr)}
                </div>
                <div style="color:#9CA3AF;font-size:0.8rem;margin-top:0.3rem;">
                    {base_label}: {_fmt_inr(base_for_inspection)} ·
                    Net inspection: {_fmt_inr(breakdown.net_adjustment_inr)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        if pct_pred is not None and log_bundle is not None:
            m2_title = "Log-OLS Dual-Solver Benchmark"
            m2_display = (
                "DIVERGED"
                if log_bundle.method2_log.diverged
                else _fmt_inr(pct_pred.learned_log_price_m1)
            )
            log_gap = (
                abs(pct_pred.learned_log_price_m1 - pct_pred.learned_log_price_m2)
                if not log_bundle.method2_log.diverged
                else 0.0
            )
            m2_sub = (
                f"Learned market rate: {log_bundle.learned_monthly_pct:.2f}%/mo · "
                f"M1 vs M2 gap: {_fmt_inr(log_gap)}"
            )
            sync_status = log_bundle.comparison_log.status
        else:
            m2_title = "Base Model · Batch Gradient Descent"
            m2_display = (
                "DIVERGED"
                if bundle.method2.diverged
                else _fmt_inr(prediction.clamped_price_method2)
            )
            m2_sub = (
                "Exceeded stability threshold"
                if bundle.method2.diverged
                else f"Base M1 vs M2 gap: {_fmt_inr(prediction.prediction_gap)}"
            )
            sync_status = bundle.comparison.status
        st.markdown(
            f"""
            <div class="gp-card-violet">
                <div class="gp-label">{m2_title}</div>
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
        if adjusted_verdict:
            v_cls = (
                "gp-badge-agree"
                if adjusted_verdict == "Good Deal"
                else (
                    "gp-badge-danger"
                    if adjusted_verdict == "Overpriced"
                    else "gp-badge-info"
                )
            )
            verdict_html = f"<span class='gp-badge {v_cls}'>{adjusted_verdict}</span>"
        asking_delta_html = ""
        if asking_val > 0:
            diff = asking_val - breakdown.adjusted_price_inr
            rel_word = "above" if diff > 0 else "below"
            asking_delta_html = (
                f"Asking is {_fmt_inr(abs(diff))} {rel_word} adjusted quote"
            )
        st.markdown(
            f"""
            <div class="gp-card">
                <div class="gp-label">Grade, Sync &amp; Deal Verdict</div>
                <div style="margin:0.35rem 0;">
                    {_status_badge_html(sync_status)} &nbsp; {verdict_html}
                </div>
                <div style="color:#94A3B8;font-size:0.8rem;">
                    {breakdown.device_grade}
                    {(' · ' + asking_delta_html) if asking_delta_html else ''}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_pi_low = pct_pred.pi_lower if pct_pred is not None else prediction.pi_lower
    active_pi_high = pct_pred.pi_upper if pct_pred is not None else prediction.pi_upper
    active_pi_reason = (
        pct_pred.pi_unavailable_reason
        if pct_pred is not None
        else prediction.pi_unavailable_reason
    )
    if pct_pred is not None and active_pi_low is not None and active_pi_high is not None:
        active_pi_low *= breakdown.multiplier
        active_pi_high *= breakdown.multiplier

    st.plotly_chart(
        build_valuation_gauge_figure(
            prediction,
            asking_val if asking_val > 0 else None,
            adjusted_price=breakdown.adjusted_price_inr,
            pi_lower_override=active_pi_low,
            pi_upper_override=active_pi_high,
        ),
        use_container_width=True,
    )

    if pct_pred is not None and log_bundle is not None:
        b1, b2, b3, b4 = st.columns(4)
        b1.metric(
            "Original MRP",
            _fmt_inr(orig_mrp_val) if orig_mrp_val else "Inferred from Log-OLS",
        )
        b2.metric(
            f"Retention ({monthly_dep_pct:.2f}%/mo)",
            f"{pct_pred.retention_pct:.1f}%",
        )
        b3.metric("Learned Log-OLS Rate", f"{log_bundle.learned_monthly_pct:.2f}% / mo")
        b4.metric("7-Point Inspection Net", _fmt_inr(breakdown.net_adjustment_inr))
    else:
        m1 = bundle.method1
        age_contrib = m1.coefficients.get("age_months", 0.0) * age_val
        stor_contrib = m1.coefficients.get("storage_gb", 0.0) * storage_val
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Base Value (β₀)", _fmt_inr(m1.intercept))
        b2.metric("Age Depreciation", _fmt_inr(age_contrib))
        b3.metric("Storage Premium", _fmt_inr(stor_contrib))
        b4.metric("7-Point Inspection Net", _fmt_inr(breakdown.net_adjustment_inr))

    with st.expander("7-Point Inspection Breakdown (Itemized ₹ Impact)", expanded=False):
        insp_rows = [
            {
                "Evaluation Pillar": item.category,
                "Selected Condition": item.detail,
                "Impact (₹)": item.delta_inr,
            }
            for item in breakdown.items
        ]
        st.dataframe(pd.DataFrame(insp_rows), use_container_width=True, hide_index=True)

    if active_pi_low is not None and active_pi_high is not None:
        pi_dof = (
            log_bundle.dof
            if pct_pred is not None and log_bundle is not None
            else len(df) - len(bundle.dataset.feature_names) - 1
        )
        st.info(
            f"**95% Prediction Interval:** {_fmt_inr(active_pi_low)} to "
            f"{_fmt_inr(active_pi_high)} (exact Student's t critical value, "
            f"df = {pi_dof})."
        )
    elif active_pi_reason:
        st.warning(active_pi_reason)

    active_warnings = (
        [w for w in prediction.warnings if "Negative Extrapolation" not in w]
        if pct_pred is not None
        else prediction.warnings
    )
    for warn in active_warnings:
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

    catalog_df = build_model_catalog_table(bundle.dataset.df)
    if not catalog_df.empty:
        with st.expander(
            f"Phone Model Catalog Summary ({len(catalog_df)} Models · Original MRP vs. Resale)",
            expanded=False,
        ):
            st.dataframe(catalog_df, use_container_width=True, hide_index=True)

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
