from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ScreenCondition = Literal[
    "Flawless Original",
    "Minor Scratches",
    "Heavy Scratches / Dead Pixels",
    "Cracked / Non-Original Display",
]

BodyCondition = Literal[
    "Superb (Like New)",
    "Good (Light Scuffs)",
    "Fair (Dents / Back Crack)",
    "Damaged (Bent Frame / Missing Parts)",
]

WarrantyStatus = Literal[
    "In Brand Warranty + Valid Bill",
    "Out of Warranty + Valid Bill",
    "No Bill / Out of Warranty",
]

SCREEN_DELTAS: dict[ScreenCondition, float] = {
    "Flawless Original": 0.0,
    "Minor Scratches": -0.08,
    "Heavy Scratches / Dead Pixels": -0.24,
    "Cracked / Non-Original Display": -0.42,
}

BODY_DELTAS: dict[BodyCondition, float] = {
    "Superb (Like New)": 0.0,
    "Good (Light Scuffs)": -0.05,
    "Fair (Dents / Back Crack)": -0.15,
    "Damaged (Bent Frame / Missing Parts)": -0.30,
}

WARRANTY_DELTAS: dict[WarrantyStatus, float] = {
    "In Brand Warranty + Valid Bill": 0.08,
    "Out of Warranty + Valid Bill": 0.02,
    "No Bill / Out of Warranty": 0.0,
}

FUNCTIONAL_FAULTS: dict[str, tuple[str, float]] = {
    "camera_fault": ("Front / Rear Camera Issue", -0.10),
    "audio_fault": ("Speaker / Mic / Earpiece Issue", -0.08),
    "biometric_fault": ("Fingerprint / Face ID Not Working", -0.09),
    "connectivity_fault": ("Wi-Fi / Network / Charging Port Issue", -0.10),
    "water_damage": ("Liquid / Water Damage", -0.35),
}


@dataclass(frozen=True)
class DeviceInspection:
    powers_on: bool = True
    screen_condition: ScreenCondition = "Flawless Original"
    body_condition: BodyCondition = "Superb (Like New)"
    battery_health_pct: int = 85
    warranty_status: WarrantyStatus = "Out of Warranty + Valid Bill"
    has_original_box: bool = False
    has_original_charger: bool = False
    faults: tuple[str, ...] = ()


@dataclass(frozen=True)
class InspectionLineItem:
    category: str
    detail: str
    delta_inr: float


@dataclass(frozen=True)
class InspectionBreakdown:
    base_price_inr: float
    adjusted_price_inr: float
    net_adjustment_inr: float
    multiplier: float
    device_grade: str
    items: list[InspectionLineItem] = field(default_factory=list)


def _battery_delta_pct(battery_health_pct: int) -> tuple[str, float]:
    if battery_health_pct >= 90:
        return (f"Battery Health {battery_health_pct}% (Peak)", 0.02)
    if battery_health_pct >= 80:
        return (f"Battery Health {battery_health_pct}% (Healthy)", 0.0)
    if battery_health_pct >= 70:
        return (f"Battery Health {battery_health_pct}% (Moderate Wear)", -0.08)
    return (f"Battery Health {battery_health_pct}% (Service Recommended)", -0.16)


def _derive_grade(inspection: DeviceInspection, multiplier: float) -> str:
    if not inspection.powers_on or "water_damage" in inspection.faults or multiplier < 0.55:
        return "Grade D · Needs Repair / Scrap"
    if (
        inspection.screen_condition == "Flawless Original"
        and inspection.body_condition == "Superb (Like New)"
        and inspection.battery_health_pct >= 85
        and not inspection.faults
    ):
        return "Grade A · Mint"
    if multiplier >= 0.85 and not inspection.faults:
        return "Grade B · Good"
    return "Grade C · Fair"


def evaluate_cashify_inspection(
    base_price_inr: float,
    inspection: DeviceInspection,
) -> InspectionBreakdown:
    """Apply Cashify-inspired 7-point condition, battery, warranty & accessory adjustments."""
    base = max(0.0, float(base_price_inr))
    items: list[InspectionLineItem] = []

    if base <= 0.0:
        return InspectionBreakdown(
            base_price_inr=0.0,
            adjusted_price_inr=0.0,
            net_adjustment_inr=0.0,
            multiplier=0.0,
            device_grade=_derive_grade(inspection, 0.0),
            items=[InspectionLineItem("Base Model", "Clamped base estimate is ₹0", 0.0)],
        )

    if not inspection.powers_on:
        scrap_val = round(base * 0.15, 2)
        deduction = scrap_val - base
        items.append(
            InspectionLineItem(
                "Power & Boot",
                "Device does not power on (parts/scrap valuation at 15%)",
                deduction,
            )
        )
        return InspectionBreakdown(
            base_price_inr=base,
            adjusted_price_inr=scrap_val,
            net_adjustment_inr=deduction,
            multiplier=0.15,
            device_grade="Grade D · Non-Working / Scrap",
            items=items,
        )

    pct_sum = 0.0

    screen_pct = SCREEN_DELTAS[inspection.screen_condition]
    pct_sum += screen_pct
    items.append(
        InspectionLineItem(
            "Screen & Display",
            inspection.screen_condition,
            round(base * screen_pct, 2),
        )
    )

    body_pct = BODY_DELTAS[inspection.body_condition]
    pct_sum += body_pct
    items.append(
        InspectionLineItem(
            "Body & Chassis",
            inspection.body_condition,
            round(base * body_pct, 2),
        )
    )

    bat_label, bat_pct = _battery_delta_pct(inspection.battery_health_pct)
    pct_sum += bat_pct
    items.append(
        InspectionLineItem("Battery Health", bat_label, round(base * bat_pct, 2))
    )

    for fault_key in inspection.faults:
        if fault_key in FUNCTIONAL_FAULTS:
            fault_label, fault_pct = FUNCTIONAL_FAULTS[fault_key]
            pct_sum += fault_pct
            items.append(
                InspectionLineItem(
                    "Functional Check",
                    fault_label,
                    round(base * fault_pct, 2),
                )
            )

    war_pct = WARRANTY_DELTAS[inspection.warranty_status]
    pct_sum += war_pct
    items.append(
        InspectionLineItem(
            "Warranty & Invoice",
            inspection.warranty_status,
            round(base * war_pct, 2),
        )
    )

    # Cap cumulative percentage multiplier to [0.15, 1.15] so severe defects stay realistic
    multiplier = min(1.15, max(0.15, 1.0 + pct_sum))
    pct_adjusted = base * multiplier

    accessory_bonus = 0.0
    if inspection.has_original_box:
        accessory_bonus += 500.0
        items.append(
            InspectionLineItem("Accessories", "Original Box (IMEI match)", 500.0)
        )
    if inspection.has_original_charger:
        accessory_bonus += 600.0
        items.append(
            InspectionLineItem("Accessories", "Original Fast Charger & Cable", 600.0)
        )

    final_price = max(0.0, round(pct_adjusted + accessory_bonus, 2))
    net_adj = round(final_price - base, 2)
    grade = _derive_grade(inspection, multiplier)

    return InspectionBreakdown(
        base_price_inr=base,
        adjusted_price_inr=final_price,
        net_adjustment_inr=net_adj,
        multiplier=multiplier,
        device_grade=grade,
        items=items,
    )
