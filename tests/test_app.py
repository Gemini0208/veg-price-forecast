"""Smoke tests for the Streamlit app, using Streamlit's built-in test runner.

They open the app, switch through every vegetable, market and price type, and run a manual
forecast, checking that nothing raises an error.
"""
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app.py"
MODEL_META = APP.parent / "models" / "model_meta.json"

pytestmark = pytest.mark.skipif(not MODEL_META.exists(), reason="no saved model yet")


@pytest.fixture(scope="module")
def at():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP), default_timeout=120)
    app.run()
    return app


def test_app_starts_without_errors(at):
    assert not at.exception
    assert at.title[0].value == "Carrot · Dambulla · Wholesale"
    assert len(at.metric) >= 3                       # last price, forecast, range


@pytest.mark.parametrize("ptype", ["Wholesale", "Retail"])
@pytest.mark.parametrize("market", ["Dambulla", "Pettah"])
def test_every_vegetable_market_and_type(at, market, ptype):
    from src.features import ITEMS

    at.sidebar.radio[0].set_value(market)
    at.sidebar.radio[1].set_value(ptype)
    for item in ITEMS:
        at.sidebar.selectbox[0].set_value(item).run()
        assert not at.exception, f"{item} / {market} / {ptype}"


def test_manual_forecast(at):
    at.sidebar.selectbox[0].set_value("Beans")
    at.sidebar.radio[0].set_value("Pettah")
    at.sidebar.radio[1].set_value("Retail")
    at.run()
    at.button[0].click().run()                       # the form's "Forecast" button
    assert not at.exception
    assert not at.error
    labels = [m.label for m in at.metric]
    assert "Today's price" in labels
