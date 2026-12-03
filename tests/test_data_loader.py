from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataLoadError, inspect_csv_headers, load_dataset

FIXTURES = Path("data/fixtures")


def test_load_default_indian_dataset() -> None:
    loaded = load_dataset("data/sample_phones_india.csv")
    assert loaded.feature_names == ["age_months", "storage_gb"]
    assert loaded.target_name == "price_inr"
    assert loaded.quality.raw_row_count >= 500
    assert loaded.quality.valid_row_count >= 500
    assert loaded.quality.dropped_nan_rows == 0
    assert loaded.quality.dropped_invalid_domain_rows == 0


def test_load_extended_features_mode() -> None:
    loaded = load_dataset("data/sample_phones_india.csv", include_extended=True)
    assert "age_months" in loaded.feature_names
    assert "storage_gb" in loaded.feature_names
    assert "original_price_inr" in loaded.feature_names
    assert "ram_gb" in loaded.feature_names
    assert "condition_score" in loaded.feature_names
    assert any(col.startswith("brand_") for col in loaded.feature_names)


def test_dirty_strings_sanitization_and_counts() -> None:
    loaded = load_dataset(FIXTURES / "dirty_strings.csv")
    q = loaded.quality
    assert q.raw_row_count == 13
    assert q.dropped_nan_rows == 2
    assert q.dropped_invalid_domain_rows == 3
    assert q.dropped_duplicate_rows == 1
    assert q.valid_row_count == 7
    assert (loaded.df["age_months"] >= 0).all()
    assert (loaded.df["storage_gb"] > 0).all()
    assert (loaded.df["price_inr"] > 0).all()


def test_empty_and_missing_cols_raise_structured_error() -> None:
    with pytest.raises(DataLoadError) as empty_exc:
        load_dataset(FIXTURES / "empty.csv")
    assert "empty" in str(empty_exc.value).lower()

    with pytest.raises(DataLoadError) as missing_exc:
        load_dataset(FIXTURES / "missing_cols.csv")
    assert missing_exc.value.detected_columns == ["brand", "model_name", "cost"]
    assert "age_months" in missing_exc.value.expected_columns


def test_column_mapping_and_header_inspection() -> None:
    csv_text = (
        "months_old,mem_gb,selling_inr\n"
        "10,128,28000\n"
        "20,64,19000\n"
        "30,128,20000\n"
        "5,256,41000\n"
    )
    headers = inspect_csv_headers(io.StringIO(csv_text))
    assert headers == ["months_old", "mem_gb", "selling_inr"]
    loaded = load_dataset(
        io.StringIO(csv_text),
        column_mapping={
            "age_months": "months_old",
            "storage_gb": "mem_gb",
            "price_inr": "selling_inr",
        },
    )
    assert loaded.quality.valid_row_count == 4
    assert loaded.feature_names == ["age_months", "storage_gb"]


def test_kaggle_schema_auto_adapter() -> None:
    df = pd.DataFrame(
        {
            "device_brand": ["Samsung", "Apple", "OnePlus", "Xiaomi"],
            "days_used": [304.4, 608.8, 152.2, 456.6],
            "internal_memory": [128, 64, 256, 128],
            "normalized_used_price": [4.9, 5.1, 5.3, 4.6],
        }
    )
    loaded = load_dataset(df)
    assert "Kaggle used_device_data.csv adapter" in loaded.quality.source_note
    assert loaded.df["age_months"].iloc[0] == pytest.approx(10.0)
    assert loaded.df["storage_gb"].iloc[2] == pytest.approx(256.0)
    assert loaded.df["price_inr"].iloc[0] == pytest.approx(float(np.exp(4.9) * 90.0))
