"""Smoke tests for the Streamlit app, using Streamlit's built-in test runner.

They open the app, switch through every vegetable, market and price type, and run a forecast
from typed-in prices, checking that nothing raises an error.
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
    labels = [m.label for m in at.metric]
    assert "Expected, next 1½ weeks" in labels
    assert "Likely between" in labels


@pytest.mark.parametrize("ptype", ["Wholesale", "Retail"])
@pytest.mark.parametrize("market", ["Dambulla", "Pettah"])
def test_every_vegetable_market_and_type(at, market, ptype):
    from src.features import ITEMS

    at.radio[0].set_value(market)
    at.radio[1].set_value(ptype)
    for item in ITEMS:
        at.selectbox[0].set_value(item).run()
        assert not at.exception, f"{item} / {market} / {ptype}"


def test_forecast_from_typed_price(at):
    at.selectbox[0].set_value("Beans")
    at.radio[0].set_value("Pettah")
    at.radio[1].set_value("Retail")
    at.run()
    at.number_input[0].set_value(650.0)              # "Today's price"
    at.button[0].click().run()                       # the form's "Get forecast" button
    assert not at.exception
    assert not at.error
    today = [m for m in at.metric if m.label == "Today's price"]
    assert today and today[0].value == "Rs 650"
