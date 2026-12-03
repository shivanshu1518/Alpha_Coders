from __future__ import annotations

import pandas as pd


def get_model_labels(df: pd.DataFrame) -> list[str]:
    """Return sorted 'Brand · Model' choices if brand/model_name columns exist."""
    if not {"brand", "model_name"}.issubset(df.columns):
        return []
    pairs = (
        df[["brand", "model_name"]]
        .dropna()
        .assign(
            brand=lambda d: d["brand"].astype(str).str.strip(),
            model_name=lambda d: d["model_name"].astype(str).str.strip(),
        )
        .drop_duplicates()
        .sort_values(["brand", "model_name"])
    )
    return [f"{row.brand} · {row.model_name}" for row in pairs.itertuples(index=False)]


def lookup_model_profile(df: pd.DataFrame, model_label: str) -> dict[str, object] | None:
    """Return catalog specs, MRP, and market stats for a 'Brand · Model' selection."""
    if " · " not in model_label or not {"brand", "model_name"}.issubset(df.columns):
        return None
    brand, model_name = model_label.split(" · ", 1)
    sub = df[
        (df["brand"].astype(str).str.strip() == brand)
        & (df["model_name"].astype(str).str.strip() == model_name)
    ]
    if sub.empty:
        return None

    storages = sorted(int(s) for s in sub["storage_gb"].dropna().unique().tolist())
    orig_mrp = (
        float(sub["original_price_inr"].median())
        if "original_price_inr" in sub.columns and sub["original_price_inr"].notna().any()
        else None
    )
    ram_gb = (
        int(round(float(sub["ram_gb"].median())))
        if "ram_gb" in sub.columns and sub["ram_gb"].notna().any()
        else None
    )
    rel_year = (
        int(round(float(sub["release_year"].median())))
        if "release_year" in sub.columns and sub["release_year"].notna().any()
        else None
    )
    avg_resale = float(sub["price_inr"].mean())

    # Storage-specific MRP lookup when multiple variants exist
    mrp_by_storage: dict[int, float] = {}
    if "original_price_inr" in sub.columns:
        for st_val, grp in sub.groupby("storage_gb"):
            if grp["original_price_inr"].notna().any():
                mrp_by_storage[int(st_val)] = float(grp["original_price_inr"].median())

    return {
        "brand": brand,
        "model_name": model_name,
        "original_price_inr": orig_mrp,
        "mrp_by_storage": mrp_by_storage,
        "ram_gb": ram_gb,
        "release_year": rel_year,
        "storage_options": storages,
        "avg_resale_inr": avg_resale,
        "listing_count": int(len(sub)),
    }


def build_model_catalog_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the dataset into a clean per-model catalog table."""
    if not {"brand", "model_name"}.issubset(df.columns):
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    grouped = df.groupby(["brand", "model_name"], sort=True)
    for (brand, model_name), grp in grouped:
        avg_resale = float(grp["price_inr"].mean())
        orig_mrp = (
            float(grp["original_price_inr"].median())
            if "original_price_inr" in grp.columns and grp["original_price_inr"].notna().any()
            else None
        )
        ret_pct = (
            round((avg_resale / orig_mrp) * 100.0, 1)
            if orig_mrp and orig_mrp > 0
            else None
        )
        ram_val = (
            int(round(float(grp["ram_gb"].median())))
            if "ram_gb" in grp.columns and grp["ram_gb"].notna().any()
            else None
        )
        rel_year = (
            int(round(float(grp["release_year"].median())))
            if "release_year" in grp.columns and grp["release_year"].notna().any()
            else None
        )
        storages = "/".join(
            f"{int(s)}G" for s in sorted(grp["storage_gb"].dropna().unique().tolist())
        )
        rows.append(
            {
                "Brand": brand,
                "Model": model_name,
                "Year": rel_year,
                "RAM (GB)": ram_val,
                "Storage Variants": storages,
                "Original Price (₹)": round(orig_mrp, 0) if orig_mrp else None,
                "Avg Est. Resale (₹)": round(avg_resale, 0),
                "Avg Retention %": ret_pct,
                "Listings": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)
