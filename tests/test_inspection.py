from __future__ import annotations

import pytest

from src.inspection import DeviceInspection, evaluate_cashify_inspection


def test_pristine_default_inspection_preserves_base_price() -> None:
    insp = DeviceInspection(
        powers_on=True,
        screen_condition="Flawless Original",
        body_condition="Superb (Like New)",
        battery_health_pct=85,
        warranty_status="No Bill / Out of Warranty",
        has_original_box=False,
        has_original_charger=False,
        faults=(),
    )
    res = evaluate_cashify_inspection(25000.0, insp)
    assert res.adjusted_price_inr == pytest.approx(25000.0)
    assert res.net_adjustment_inr == pytest.approx(0.0)
    assert "Grade A" in res.device_grade


def test_defects_and_dead_device_reduce_quote() -> None:
    cracked = DeviceInspection(
        powers_on=True,
        screen_condition="Cracked / Non-Original Display",
        body_condition="Fair (Dents / Back Crack)",
        battery_health_pct=74,
        warranty_status="No Bill / Out of Warranty",
        faults=("camera_fault",),
    )
    res_cracked = evaluate_cashify_inspection(20000.0, cracked)
    # -0.42 -0.15 -0.08 -0.10 = -0.75 -> multiplier 0.25 -> ₹5,000
    assert res_cracked.adjusted_price_inr == pytest.approx(5000.0)
    assert "Grade D" in res_cracked.device_grade

    dead = DeviceInspection(powers_on=False)
    res_dead = evaluate_cashify_inspection(20000.0, dead)
    assert res_dead.adjusted_price_inr == pytest.approx(3000.0)
    assert "Scrap" in res_dead.device_grade


def test_warranty_and_accessories_add_bonus() -> None:
    mint_box = DeviceInspection(
        powers_on=True,
        screen_condition="Flawless Original",
        body_condition="Superb (Like New)",
        battery_health_pct=96,
        warranty_status="In Brand Warranty + Valid Bill",
        has_original_box=True,
        has_original_charger=True,
    )
    res = evaluate_cashify_inspection(20000.0, mint_box)
    # +0.02 battery +0.08 warranty = 1.10 * 20000 = 22000 + 500 + 600 = 23100
    assert res.adjusted_price_inr == pytest.approx(23100.0)
    assert res.net_adjustment_inr == pytest.approx(3100.0)
