from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

REQUIRED_COLUMNS: tuple[str, str, str] = ("age_months", "storage_gb", "price_inr")


@dataclass(frozen=True)
class DataQualityReport:
    raw_row_count: int
    valid_row_count: int
    dropped_nan_rows: int
    dropped_invalid_domain_rows: int
    dropped_duplicate_rows: int
    outlier_indices: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_note: str = ""


@dataclass(frozen=True)
class LoadedDataset:
    df: pd.DataFrame
    feature_names: list[str]  # Default: ["age_months", "storage_gb"]
    target_name: str  # "price_inr"
    quality: DataQualityReport


@dataclass(frozen=True)
class SolverResult:
    method_name: str
    intercept: float
    # Raw-unit slopes, e.g., {"age_months": -437.88, "storage_gb": 84.98}
    coefficients: dict[str, float]
    formula_str: str
    rmse: float
    mae: float
    r2: float
    fit_time_ms: float
    converged: bool
    diverged: bool
    iterations: int
    used_fallback: bool
    fallback_reason: str | None = None
    learning_rate_used: float | None = None
    eta_max: float | None = None
    cond_x: float | None = None
    cond_xtx: float | None = None
    rank: int | None = None
    loss_history: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class ComparisonReport:
    status: Literal["AGREE", "PARTIAL_AGREE", "DISAGREE", "DIVERGED"]
    max_coef_diff: float
    rel_coef_diff: float
    max_pred_diff: float
    rmse_diff: float
    summary_headline: str
    explanation_bullets: list[str]
    diagnostics: dict[str, float | int | str | bool]


@dataclass(frozen=True)
class PredictionOutput:
    raw_price_method1: float
    clamped_price_method1: float
    raw_price_method2: float
    clamped_price_method2: float
    prediction_gap: float
    pi_lower: float | None  # None when df <= 0 or singular
    pi_upper: float | None
    pi_unavailable_reason: str | None
    is_extrapolation: bool
    is_negative_clamped: bool
    warnings: list[str] = field(default_factory=list)
    deal_verdict: str | None = None  # "Good Deal" | "Fair Price" | "Overpriced"


@dataclass(frozen=True)
class TrainingBundle:
    dataset: LoadedDataset
    method1: SolverResult  # Normal Equations (+ SVD fallback)
    method2: SolverResult  # Batch Gradient Descent
    comparison: ComparisonReport
    bonus_huber: SolverResult | None = None
    bonus_ridge_cf: SolverResult | None = None
    bonus_ridge_gd: SolverResult | None = None
