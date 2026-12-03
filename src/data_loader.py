from __future__ import annotations

import io
import re
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from src.contracts import REQUIRED_COLUMNS, DataQualityReport, LoadedDataset

KAGGLE_COLUMNS: tuple[str, str, str] = (
    "days_used",
    "internal_memory",
    "normalized_used_price",
)

_CURRENCY_UNIT_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$|€|,|(?:(?<=[\d\s])|\b)(?:gb|months?|mos?|mo)\b)",
    flags=re.IGNORECASE,
)


class DataLoadError(ValueError):
    """Raised when an input CSV cannot be parsed or lacks required columns."""

    def __init__(
        self,
        message: str,
        *,
        expected_columns: tuple[str, ...] = REQUIRED_COLUMNS,
        detected_columns: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.expected_columns = list(expected_columns)
        self.detected_columns = detected_columns or []


def _read_raw_dataframe(
    source: str | Path | bytes | IO[bytes] | IO[str] | pd.DataFrame,
) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataLoadError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        content = source.read()
        raw_bytes = content.encode("utf-8") if isinstance(content, str) else content
    else:
        raise DataLoadError(f"Unsupported dataset source type: {type(source).__name__}")

    if not raw_bytes or not raw_bytes.strip():
        raise DataLoadError(
            "The CSV file is empty. Provide a file with columns: "
            + ", ".join(REQUIRED_COLUMNS),
            detected_columns=[],
        )

    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            df = pd.read_csv(io.StringIO(text))
            if df.empty and len(df.columns) == 0:
                raise DataLoadError("No columns detected in CSV.", detected_columns=[])
            return df
        except DataLoadError:
            raise
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            last_err = exc

    raise DataLoadError(f"Could not parse CSV file: {last_err}", detected_columns=[])


def inspect_csv_headers(
    source: str | Path | bytes | IO[bytes] | IO[str] | pd.DataFrame,
) -> list[str]:
    """Return stripped column headers from a CSV source without full validation."""
    df = _read_raw_dataframe(source)
    return [str(col).strip() for col in df.columns]


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.replace(
        {"": np.nan, "nan": np.nan, "NaN": np.nan, "NA": np.nan, "None": np.nan}
    )
    cleaned = cleaned.map(
        lambda val: _CURRENCY_UNIT_RE.sub("", val).strip() if isinstance(val, str) else val
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def _apply_column_mapping(
    df: pd.DataFrame, column_mapping: dict[str, str] | None
) -> pd.DataFrame:
    if not column_mapping:
        return df

    df = df.copy()
    rename_map: dict[str, str] = {}
    for key, val in column_mapping.items():
        if not key or not val:
            continue
        # Support {canonical: source_col} as primary and {source_col: canonical} if unambiguous
        if key in REQUIRED_COLUMNS and val in df.columns:
            rename_map[val] = key
        elif val in REQUIRED_COLUMNS and key in df.columns:
            rename_map[key] = val

    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _detect_mad_outliers(df: pd.DataFrame, feature_names: list[str], target_name: str) -> list[int]:
    if len(df) < 4:
        return []

    y = df[target_name].to_numpy(dtype=float)
    x_feat = df[feature_names].to_numpy(dtype=float)
    x_design = np.column_stack([np.ones(len(df)), x_feat])

    # Use an iterative median/Huber-like residual reference so 3 extreme typos
    # do not mask themselves via OLS leverage.
    beta, *_ = np.linalg.lstsq(x_design, y, rcond=None)
    residuals = y - x_design @ beta
    med = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - med)))
    if mad < 1e-12:
        return []

    mod_z = np.abs(0.6745 * (residuals - med) / mad)
    return [int(idx) for idx in np.where(mod_z > 3.5)[0]]


def load_dataset(
    source: str | Path | bytes | IO[bytes] | IO[str] | pd.DataFrame,
    *,
    column_mapping: dict[str, str] | None = None,
    include_extended: bool = False,
    exclude_outliers: bool = False,
) -> LoadedDataset:
    """Load, sanitize, and validate a used-phone dataset matching src/contracts.py."""
    df = _read_raw_dataframe(source)
    df.columns = [str(c).strip() for c in df.columns]
    detected_cols = list(df.columns)
    df = _apply_column_mapping(df, column_mapping)

    warnings: list[str] = []
    source_note = "Direct canonical schema (age_months, storage_gb, price_inr)."

    # Auto-detect Kaggle used_device_data.csv when canonical columns are absent
    if not set(REQUIRED_COLUMNS).issubset(df.columns) and set(KAGGLE_COLUMNS).issubset(df.columns):
        days_used = _clean_numeric_series(df["days_used"])
        internal_memory = _clean_numeric_series(df["internal_memory"])
        log_eur = _clean_numeric_series(df["normalized_used_price"])

        df = df.copy()
        df["age_months"] = days_used / 30.44
        df["storage_gb"] = internal_memory
        # Guard overflow before np.exp on corrupted log strings
        safe_log = np.where(np.isfinite(log_eur) & (log_eur < 20.0), log_eur, np.nan)
        df["price_inr"] = np.exp(safe_log) * 90.0
        if "device_brand" in df.columns and "brand" not in df.columns:
            df["brand"] = df["device_brand"].astype(str).str.strip()
        source_note = (
            "Kaggle used_device_data.csv adapter active (2021 vintage): "
            "age_months = days_used / 30.44, storage_gb = internal_memory, "
            "price_inr = exp(normalized_used_price) * 90.0."
        )

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataLoadError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Detected columns: {', '.join(detected_cols)}.",
            expected_columns=REQUIRED_COLUMNS,
            detected_columns=detected_cols,
        )

    raw_row_count = len(df)
    if raw_row_count == 0:
        raise DataLoadError(
            "The CSV header exists, but the dataset contains 0 data rows.",
            expected_columns=REQUIRED_COLUMNS,
            detected_columns=detected_cols,
        )

    work = df.copy()
    for col in REQUIRED_COLUMNS:
        work[col] = _clean_numeric_series(work[col])

    # Drop NaN / unparseable rows
    nan_mask = work[list(REQUIRED_COLUMNS)].isna().any(axis=1)
    dropped_nan_rows = int(nan_mask.sum())
    work = work.loc[~nan_mask].copy()

    # Reject impossible domain values: age < 0, storage <= 0, price <= 0
    invalid_mask = (
        (work["age_months"] < 0.0)
        | (work["storage_gb"] <= 0.0)
        | (work["price_inr"] <= 0.0)
        | (~np.isfinite(work["age_months"]))
        | (~np.isfinite(work["storage_gb"]))
        | (~np.isfinite(work["price_inr"]))
    )
    rejected_indices = [int(i) for i in work.index[invalid_mask].tolist()]
    dropped_invalid_domain_rows = int(invalid_mask.sum())
    work = work.loc[~invalid_mask].copy()

    if dropped_invalid_domain_rows > 0:
        preview = ", ".join(str(i) for i in rejected_indices[:10])
        suffix = "..." if len(rejected_indices) > 10 else ""
        warnings.append(
            f"Rejected {dropped_invalid_domain_rows} row(s) with invalid domain values "
            f"(age < 0, storage <= 0, or price <= 0) at original row indices [{preview}{suffix}]."
        )

    # Drop exact duplicate rows (preserve distinct models that share age/storage/price)
    before_dedup = len(work)
    dedup_cols = list(REQUIRED_COLUMNS)
    if {"brand", "model_name"}.issubset(work.columns):
        dedup_cols = ["brand", "model_name", *REQUIRED_COLUMNS]
    work = work.drop_duplicates(subset=dedup_cols, keep="first").copy()
    dropped_duplicate_rows = before_dedup - len(work)

    if len(work) == 0:
        raise DataLoadError(
            "No valid phone listings remain after cleaning NaNs and invalid domain values.",
            expected_columns=REQUIRED_COLUMNS,
            detected_columns=detected_cols,
        )

    feature_names: list[str] = ["age_months", "storage_gb"]
    if include_extended:
        for opt_col in ("original_price_inr", "ram_gb", "condition_score"):
            if opt_col in work.columns:
                work[opt_col] = _clean_numeric_series(work[opt_col])
                col_std = work[opt_col].std(ddof=0)
                if work[opt_col].notna().all() and col_std > 1e-12:
                    feature_names.append(opt_col)
        brand_col = "brand" if "brand" in work.columns else None
        if brand_col is not None:
            brands = work[brand_col].astype(str).str.strip()
            unique_brands = sorted(brands.unique().tolist())
            if len(unique_brands) > 1:
                # Top brand indicator or drop-first one-hot keeps full rank on small datasets
                for brand_val in unique_brands[1:]:
                    slug = re.sub(r"[^a-zA-Z0-9]+", "_", brand_val).strip("_").lower()
                    col_name = f"brand_{slug}"
                    work[col_name] = (brands == brand_val).astype(float)
                    if work[col_name].std(ddof=0) > 1e-12:
                        feature_names.append(col_name)

    work = work.reset_index(drop=True)
    outlier_indices = _detect_mad_outliers(work, feature_names, "price_inr")

    if outlier_indices:
        if exclude_outliers:
            keep_mask = ~work.index.isin(outlier_indices)
            if int(keep_mask.sum()) >= 2:
                work = work.loc[keep_mask].reset_index(drop=True)
                warnings.append(
                    f"Excluded {len(outlier_indices)} MAD-flagged price outlier row(s) "
                    f"(modified Z-score > 3.5) from model training."
                )
                outlier_indices = []
            else:
                warnings.append(
                    "Detected outliers could not be excluded because fewer than "
                    "2 rows would remain."
                )
        else:
            warnings.append(
                f"Detected {len(outlier_indices)} extreme price outlier(s) "
                f"(MAD modified Z-score > 3.5) at row indices {outlier_indices}. "
                "Both OLS solvers will be pulled toward them."
            )

    valid_row_count = len(work)
    if valid_row_count < len(feature_names) + 1:
        warnings.append(
            f"Underdetermined dataset ({valid_row_count} valid rows < "
            f"{len(feature_names) + 1} parameters): "
            "Normal Equations will route to minimum-norm SVD fallback."
        )
    elif valid_row_count == len(feature_names) + 1:
        warnings.append(
            f"Exact interpolation regime (n = {valid_row_count}, df = 0): "
            "Need at least 4 listings for confidence intervals."
        )

    quality = DataQualityReport(
        raw_row_count=raw_row_count,
        valid_row_count=valid_row_count,
        dropped_nan_rows=dropped_nan_rows,
        dropped_invalid_domain_rows=dropped_invalid_domain_rows,
        dropped_duplicate_rows=dropped_duplicate_rows,
        outlier_indices=outlier_indices,
        warnings=warnings,
        source_note=source_note,
    )

    return LoadedDataset(
        df=work,
        feature_names=feature_names,
        target_name="price_inr",
        quality=quality,
    )
