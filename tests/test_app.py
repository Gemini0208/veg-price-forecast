"""Smoke tests for the Streamlit app, using Streamlit's built-in test runner.

They check that the app opens, that a forecast works with only today's price, with example
prices for every vegetable, market and price type, and that a missing price is reported.
"""
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app.py"
MODEL_META = APP.parent / "models" / "model_meta.json"

pytestmark = pytest.mark.skipif(not MODEL_META.exists(), reason="no saved model yet")


def new_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP), default_timeout=120)
    app.run()
    return app


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_app_starts_with_empty_boxes():
    at = new_app()
    assert not at.exception
    assert at.number_input(key="today").value is None
    assert not at.metric                                  # no result before pressing the button


def test_forecast_with_only_todays_price():
    at = new_app()
    at.number_input(key="today").set_value(250.0)
    click(at, "Get forecast")
    assert not at.exception and not at.error
    assert [m.value for m in at.metric if m.label == "Today"] == ["Rs 250"]


def test_missing_todays_price_shows_a_message():
    at = new_app()
    click(at, "Get forecast")
    assert not at.exception
    assert at.error and "today's price" in at.error[0].value


@pytest.mark.parametrize("ptype", ["Wholesale", "Retail"])
@pytest.mark.parametrize("market", ["Dambulla", "Pettah"])
def test_example_prices_for_every_vegetable(market, ptype):
    from src.features import ITEMS

    at = new_app()
    at.radio[0].set_value(market)
    at.radio[1].set_value(ptype)
    for item in ITEMS:
        at.selectbox[0].set_value(item).run()
        click(at, "Use example prices")
        click(at, "Get forecast")
        assert not at.exception, f"{item} / {market} / {ptype}"
        assert not at.error, f"{item} / {market} / {ptype}: {at.error[0].value if at.error else ''}"
        assert any(m.label == "Expected, next 1½ weeks" for m in at.metric)
