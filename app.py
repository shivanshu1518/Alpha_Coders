from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import DataLoadError, load_dataset
from src.percentage_model import train_log_percentage_solvers
from src.pipeline import train_and_compare
from src.ui.sidebar import render_sidebar
from src.ui.tabs import render_tabs
from src.ui.theme import inject_greyparrot_theme


def _apply_pending_presets() -> None:
    """Apply Stress Lab or quick phone presets before widgets instantiate."""
    phone_preset = st.session_state.pop("pending_phone_preset", None)
    if phone_preset is not None:
        age_p, stor_p, ask_p, mrp_p, model_p, brand_p, ram_p = phone_preset
        if model_p:
            st.session_state["select_phone_model"] = str(model_p)
            st.session_state["_synced_phone_model"] = str(model_p)
        if brand_p:
            st.session_state["input_brand"] = str(brand_p)
        if mrp_p is not None:
            st.session_state["input_orig_mrp"] = float(mrp_p)
        if ram_p is not None:
            st.session_state["input_ram"] = float(ram_p)
        st.session_state["input_age"] = float(age_p)
        st.session_state["input_storage"] = float(stor_p)
        st.session_state["input_asking"] = float(ask_p)

    action = st.session_state.pop("pending_stress", None)
    if action is None:
        return
    if action == "no_scale":
        st.session_state["active_stress_mode"] = "no_scale"
        st.session_state["toggle_standardize"] = False
        st.session_state["toggle_auto_lr"] = False
        st.session_state["input_manual_lr"] = 0.001
    elif action == "unsafe_lr":
        st.session_state["active_stress_mode"] = "unsafe_lr"
        st.session_state["toggle_standardize"] = False
        st.session_state["toggle_auto_lr"] = False
        st.session_state["input_manual_lr"] = 0.001
    elif action == "outliers":
        st.session_state["active_stress_mode"] = "outliers"
        st.session_state["toggle_standardize"] = True
        st.session_state["toggle_auto_lr"] = True
        st.session_state["toggle_exclude_outliers"] = False
        st.session_state["toggle_bonus_solvers"] = True
    elif action == "collinear":
        st.session_state["active_stress_mode"] = "collinear"
        st.session_state["toggle_standardize"] = True
        st.session_state["toggle_auto_lr"] = True
        st.session_state["toggle_bonus_solvers"] = True
    elif action == "reset":
        st.session_state["active_stress_mode"] = None
        st.session_state["toggle_standardize"] = True
        st.session_state["toggle_auto_lr"] = True
        st.session_state["toggle_exclude_outliers"] = False


def _render_hero_banner(
    n_rows: int | None = None,
    r2_val: float | None = None,
    status: str | None = None,
    iters: int | None = None,
) -> None:
    pills_html = ""
    if n_rows is not None and r2_val is not None and status is not None and iters is not None:
        pills_html = (
            "<div class='gp-pill-row'>"
            f"<div class='gp-tele-pill'>LISTINGS: <strong>{n_rows}</strong></div>"
            f"<div class='gp-tele-pill'>R² FIT: <strong>{r2_val:.4f}</strong></div>"
            f"<div class='gp-tele-pill'>DUAL SYNC: <strong>{status}</strong></div>"
            f"<div class='gp-tele-pill'>GD ITERS: <strong>{iters}</strong></div>"
            "</div>"
        )

    r2_badge = f"R² {r2_val:.3f}" if r2_val is not None else "READY"
    status_badge = status or "OLS + GD"
    st.markdown(
        f"""
        <div class="gp-hero">
            <div style="display:flex;justify-content:space-between;align-items:center;
                        gap:1.5rem;flex-wrap:wrap;">
                <div style="flex:1;min-width:260px;">
                    <div class="gp-eyebrow">
                        <span class="gp-pulse"></span>
                        TRANSPARENT DUAL-SOLVER VALUATION INTELLIGENCE
                    </div>
                    <h1 style="margin:0;font-size:2.05rem;line-height:1.15;">
                        Used Phone Price Estimator
                    </h1>
                    <p style="margin:0.4rem 0 0 0;color:#CBD5E1;font-size:0.96rem;">
                        Closed-Form Normal Equations (with SVD safety net) vs. Lipschitz-Scaled
                        Batch Gradient Descent — live convexity proof &amp; outlier diagnostics.
                    </p>
                    {pills_html}
                </div>
                <div class="gp-hero-3d-wrap" aria-hidden="true">
                    <div class="gp-hero-phone">
                        <div class="gp-hero-phone-scan"></div>
                        <div class="gp-mono" style="font-size:0.62rem;color:#B6FF3B;">
                            AI SCAN · 3D
                        </div>
                        <div style="text-align:center;">
                            <div class="gp-mono"
                                 style="font-size:0.95rem;font-weight:700;color:#F8FAFC;">
                                {r2_badge}
                            </div>
                            <div style="font-size:0.62rem;color:#A78BFA;margin-top:2px;">
                                {status_badge}
                            </div>
                        </div>
                        <div class="gp-mono"
                             style="font-size:0.6rem;color:#9CA3AF;text-align:right;">
                            128–512 GB
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="PhonePrice AI · Dual-Solver Valuation",
        page_icon="📱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_greyparrot_theme()
    _apply_pending_presets()

    cfg = render_sidebar()

    if cfg.source is None:
        _render_hero_banner()
        st.info("Upload a CSV dataset in the sidebar to begin training and valuation.")
        return

    dataset_key = f"{cfg.dataset_label}:{cfg.stress_mode or 'clean'}"
    extra_rows = st.session_state.get("extra_records", {}).get(dataset_key, [])

    try:
        base_loaded = load_dataset(
            cfg.source,
            column_mapping=cfg.column_mapping,
            include_extended=cfg.include_extended,
            exclude_outliers=cfg.exclude_outliers,
        )
        effective_source: object = cfg.source
        effective_mapping = cfg.column_mapping
        if extra_rows:
            base_df = base_loaded.df.copy()
            extra_df = pd.DataFrame(extra_rows)
            for col in base_df.columns:
                if col not in extra_df.columns:
                    if pd.api.types.is_numeric_dtype(base_df[col]):
                        extra_df[col] = base_df[col].median()
                    else:
                        mode_vals = base_df[col].mode()
                        extra_df[col] = mode_vals.iloc[0] if not mode_vals.empty else "Other"
            effective_source = pd.concat([base_df, extra_df[base_df.columns]], ignore_index=True)
            effective_mapping = None

        bundle = train_and_compare(
            effective_source,
            column_mapping=effective_mapping,
            include_extended=cfg.include_extended,
            exclude_outliers=cfg.exclude_outliers,
            standardize=cfg.standardize,
            learning_rate=None if cfg.auto_lr else cfg.manual_lr,
            max_iter=cfg.max_iter,
            run_bonus=cfg.run_bonus,
        )
        log_bundle = train_log_percentage_solvers(
            bundle.dataset,
            standardize=cfg.standardize,
            learning_rate=None if cfg.auto_lr else cfg.manual_lr,
            max_iter=cfg.max_iter,
        )
    except DataLoadError as exc:
        _render_hero_banner()
        st.error(f"Dataset Ingestion Guardrail: {exc}")
        if exc.detected_columns:
            st.caption(
                f"Expected: {', '.join(exc.expected_columns)} · "
                f"Detected: {', '.join(exc.detected_columns)}"
            )
        return
    except Exception as exc:
        _render_hero_banner()
        st.error(f"Unexpected pipeline error handled safely: {exc}")
        return

    use_pct = cfg.pricing_mode.startswith("Percentage")
    _render_hero_banner(
        n_rows=bundle.dataset.quality.valid_row_count,
        r2_val=log_bundle.method1_log.r2 if use_pct else bundle.method1.r2,
        status=log_bundle.comparison_log.status if use_pct else bundle.comparison.status,
        iters=log_bundle.method2_log.iterations if use_pct else bundle.method2.iterations,
    )
    render_tabs(
        bundle,
        dataset_key,
        pricing_mode=cfg.pricing_mode,
        monthly_dep_pct=cfg.monthly_dep_pct,
        log_bundle=log_bundle,
    )


if __name__ == "__main__":
    main()
