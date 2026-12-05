from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from src.contracts import REQUIRED_COLUMNS
from src.data_loader import DataLoadError, inspect_csv_headers

DEFAULT_SAMPLE_PATH = Path("data/sample_phones_india.csv")
KAGGLE_SAMPLE_PATH = Path("data/used_device_data.csv")
OUTLIER_FIXTURE_PATH = Path("data/fixtures/extreme_outliers.csv")
COLLINEAR_FIXTURE_PATH = Path("data/fixtures/near_collinear.csv")


@dataclass(frozen=True)
class SidebarConfig:
    dataset_label: str
    source: Path | bytes | None
    column_mapping: dict[str, str] | None
    include_extended: bool
    exclude_outliers: bool
    standardize: bool
    auto_lr: bool
    manual_lr: float | None
    max_iter: int
    run_bonus: bool
    stress_mode: str | None
    pricing_mode: str
    monthly_dep_pct: float


def render_sidebar() -> SidebarConfig:
    """Render dataset, feature, and dual-solver controls in the sidebar."""
    with st.sidebar:
        st.markdown(
            "<div class='gp-eyebrow'>TELEMETRY & SOLVER CONTROLS</div>",
            unsafe_allow_html=True,
        )
        dataset_options = [
            "Default Indian Phones (576 rows)",
            "Kaggle Refurbished Phones (Adapter)",
            "Upload Custom CSV",
        ]
        dataset_label = st.selectbox(
            "Dataset Source",
            options=dataset_options,
            index=0,
            key="dataset_source",
        )

        stress_mode: str | None = st.session_state.get("active_stress_mode")
        source: Path | bytes | None = None
        column_mapping: dict[str, str] | None = None

        if stress_mode == "outliers" and OUTLIER_FIXTURE_PATH.exists():
            source = OUTLIER_FIXTURE_PATH
            st.warning("Stress Lab active: 3 Typo Outliers fixture loaded.")
        elif stress_mode == "collinear" and COLLINEAR_FIXTURE_PATH.exists():
            source = COLLINEAR_FIXTURE_PATH
            st.warning("Stress Lab active: Near-Collinear fixture loaded.")
        elif dataset_label == "Default Indian Phones (576 rows)":
            source = DEFAULT_SAMPLE_PATH
        elif dataset_label == "Kaggle Refurbished Phones (Adapter)":
            if KAGGLE_SAMPLE_PATH.exists():
                source = KAGGLE_SAMPLE_PATH
                st.caption("Using local `data/used_device_data.csv` via Kaggle adapter.")
            else:
                st.info(
                    "Local `data/used_device_data.csv` not found. Upload Kaggle's CSV below "
                    "for automatic schema conversion (`days_used`, `internal_memory`, "
                    "`normalized_used_price`)."
                )
                uploaded_kaggle = st.file_uploader(
                    "Upload Kaggle used_device_data.csv",
                    type=["csv"],
                    key="kaggle_csv_uploader",
                )
                if uploaded_kaggle is not None:
                    source = uploaded_kaggle.getvalue()
        else:
            uploaded = st.file_uploader(
                "Upload Phone Sales CSV",
                type=["csv"],
                key="custom_csv_uploader",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                source = raw_bytes
                try:
                    headers = inspect_csv_headers(raw_bytes)
                    if headers and not set(REQUIRED_COLUMNS).issubset(headers) and not {
                        "days_used",
                        "internal_memory",
                        "normalized_used_price",
                    }.issubset(headers):
                        st.markdown("**Column Mapping**")
                        map_age = st.selectbox(
                            "Map -> age_months",
                            options=headers,
                            index=0,
                            key="map_age",
                        )
                        map_storage = st.selectbox(
                            "Map -> storage_gb",
                            options=headers,
                            index=min(1, len(headers) - 1),
                            key="map_storage",
                        )
                        map_price = st.selectbox(
                            "Map -> price_inr",
                            options=headers,
                            index=min(2, len(headers) - 1),
                            key="map_price",
                        )
                        column_mapping = {
                            "age_months": map_age,
                            "storage_gb": map_storage,
                            "price_inr": map_price,
                        }
                except DataLoadError as exc:
                    st.error(str(exc))

        st.divider()
        st.markdown("**Depreciation Model**")
        pricing_mode = st.selectbox(
            "Valuation Formula",
            options=[
                "Percentage Depreciation (%/month · Recommended)",
                "Flat Linear OLS (₹/month)",
            ],
            index=0,
            key="pricing_mode",
            help=(
                "Percentage mode deducts a % of remaining value each month (e.g. 2%/mo), "
                "keeping budget/keypad phones accurate instead of hitting ₹0."
            ),
        )
        monthly_dep_pct = 2.0
        if pricing_mode.startswith("Percentage"):
            monthly_dep_pct = float(
                st.slider(
                    "Monthly Depreciation Rate (%)",
                    min_value=0.5,
                    max_value=5.0,
                    value=2.0,
                    step=0.25,
                    key="monthly_dep_pct",
                )
            )

        st.divider()
        st.markdown("**Feature & Quality Pipeline**")
        include_extended = st.toggle(
            "Include Extended Features (Model MRP, RAM, Condition, Brand)",
            value=True,
            key="toggle_extended",
            help="Toggle OFF to view Problem 9's pure age + storage formula.",
        )
        exclude_outliers = st.toggle(
            "Exclude Detected Outliers (MAD > 3.5)",
            value=False,
            key="toggle_exclude_outliers",
        )
        run_bonus = st.toggle(
            "Enable Bonus Huber IRLS & L2 Ridge",
            value=True,
            key="toggle_bonus_solvers",
        )

        st.divider()
        st.markdown("**Method 2: Gradient Descent Controls**")
        standardize = st.toggle(
            "Standardize Features (Z-score)",
            value=True,
            key="toggle_standardize",
        )
        auto_lr = st.toggle(
            "Auto Learning Rate (0.9 / L_max)",
            value=True,
            key="toggle_auto_lr",
        )
        manual_lr: float | None = None
        if not auto_lr:
            manual_lr = float(
                st.number_input(
                    "Manual Learning Rate (η)",
                    min_value=1e-6,
                    max_value=10.0,
                    value=0.001,
                    step=0.001,
                    format="%.6f",
                    key="input_manual_lr",
                )
            )
        max_iter = int(
            st.number_input(
                "Max Iterations",
                min_value=50,
                max_value=50000,
                value=5000,
                step=250,
                key="input_max_iter",
            )
        )

    return SidebarConfig(
        dataset_label=dataset_label,
        source=source,
        column_mapping=column_mapping,
        include_extended=include_extended,
        exclude_outliers=exclude_outliers,
        standardize=standardize,
        auto_lr=auto_lr,
        manual_lr=manual_lr,
        max_iter=max_iter,
        run_bonus=run_bonus,
        stress_mode=stress_mode,
        pricing_mode=pricing_mode,
        monthly_dep_pct=monthly_dep_pct,
    )
