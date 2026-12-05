from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_startup_and_estimate_form_submission() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    at.number_input(key="input_age").set_value(24.0)
    at.number_input(key="input_storage").set_value(256.0)
    at.selectbox(key="select_phone_model").set_value("Apple · iPhone 15 Pro").run()
    at.selectbox(key="insp_screen").set_value("Minor Scratches")
    at.multiselect(key="insp_faults").select("Front / Rear Camera Issue")
    at.checkbox(key="insp_box").set_value(True)
    at.form_submit_button[0].click().run()
    assert not at.exception


def test_app_unscaled_gd_and_stress_buttons() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    at.toggle(key="toggle_standardize").set_value(False).run()
    assert not at.exception

    at.toggle(key="toggle_auto_lr").set_value(False).run()
    assert not at.exception

    at.button(key="stress_outliers").click().run()
    assert not at.exception

    at.button(key="stress_collinear").click().run()
    assert not at.exception

    at.button(key="stress_reset").click().run()
    assert not at.exception


def test_app_extended_mode_and_live_record_addition() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    at.toggle(key="toggle_extended").set_value(True).run()
    assert not at.exception

    at.number_input(key="add_age").set_value(10.0)
    at.number_input(key="add_storage").set_value(256.0)
    at.number_input(key="add_price").set_value(35000.0)
    at.form_submit_button[1].click().run()
    assert not at.exception

    at.button(key="preset_flagship").click().run()
    assert not at.exception

    at.button(key="preset_nokia").click().run()
    assert not at.exception

    at.button(key="preset_clamp").click().run()
    assert not at.exception

    at.selectbox(key="pricing_mode").set_value("Flat Linear OLS (₹/month)").run()
    assert not at.exception

    at.toggle(key="toggle_exclude_outliers").set_value(True).run()
    assert not at.exception
