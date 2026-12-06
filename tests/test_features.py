"""Tests for src/features.py and the clean data file.

Run from the repo root with:  pytest -q
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (FEATURES, CAT_FEATURES, HORIZON, build_features,
                          features_from_inputs)

NUM = [f for f in FEATURES if f not in CAT_FEATURES]
CLEAN_CSV = Path(__file__).resolve().parents[1] / "data" / "processed" / "vegetable_prices_clean.csv"


def make_panel(n_days=60, seed=0):
    """Small fake dataset: one vegetable, both markets, both price types."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rows = []
    for market in ["Dambulla", "Pettah"]:
        for ptype in ["Retail", "Wholesale"]:
            prices = 200 * np.exp(np.cumsum(rng.normal(0, 0.05, n_days)))
            rows += [{"Date": d, "Item": "Carrot", "Type": ptype, "Market": market, "Price": round(p, 2)}
                     for d, p in zip(dates, prices)]
    return pd.DataFrame(rows)


def one_series(df, market="Dambulla", ptype="Wholesale"):
    s = df[(df["Market"] == market) & (df["Type"] == ptype)]
    return s.sort_values("Date").reset_index(drop=True)


def test_target_is_mean_of_next_7_market_days():
    feats = one_series(build_features(make_panel()))
    for i in [10, 30, 45]:
        expected = feats.loc[i + 1:i + HORIZON, "Price"].mean()
        assert feats.loc[i, "target_price"] == pytest.approx(expected)
        assert feats.loc[i, "y"] == pytest.approx(np.log(expected / feats.loc[i, "Price"]))


def test_target_missing_when_too_few_future_prices():
    feats = one_series(build_features(make_panel()))
    # the last row has no future at all; 4 rows from the end has only 3 future prices
    assert np.isnan(feats["target_price"].iloc[-1])
    assert np.isnan(feats["target_price"].iloc[-4])


def test_no_leakage_from_future_prices():
    """Changing prices after a cut-off date must not change features on or before it."""
    panel = make_panel()
    cut = panel["Date"].sort_values().unique()[40]
    tampered = panel.copy()
    tampered.loc[tampered["Date"] > cut, "Price"] *= 3

    a = build_features(panel, with_target=False)
    b = build_features(tampered, with_target=False)
    past_a = a.loc[a["Date"] <= cut, NUM].to_numpy(dtype=float)
    past_b = b.loc[b["Date"] <= cut, NUM].to_numpy(dtype=float)
    np.testing.assert_allclose(past_a, past_b, equal_nan=True)


def test_app_features_match_notebook_features():
    """features_from_inputs (app) must give the same row as build_features (notebook)."""
    panel = make_panel()
    feats = one_series(build_features(panel, with_target=False))
    i = 45
    row = feats.loc[i]
    p = feats["Price"]
    other_m = one_series(panel, market="Pettah").loc[i, "Price"]
    other_t = one_series(panel, ptype="Retail").loc[i, "Price"]

    app = features_from_inputs("Carrot", "Dambulla", "Wholesale", row["Date"].date(),
                               last7=p[i - 6:i + 1].tolist(), price_13=p[i - 13], price_27=p[i - 27],
                               other_market=other_m, other_type=other_t)
    np.testing.assert_allclose(app.iloc[0][NUM].to_numpy(dtype=float),
                               row[NUM].to_numpy(dtype=float), rtol=1e-9)
    assert list(app.columns) == FEATURES


def test_app_features_match_notebook_with_missing_prices():
    """Blank earlier prices in the app must give the same features as gaps in the data."""
    panel = make_panel()
    s_idx = panel.index[(panel["Market"] == "Dambulla") & (panel["Type"] == "Wholesale")]
    dates = panel.loc[s_idx, "Date"].sort_values().unique()
    i = 45
    gap_days = [dates[i - 2], dates[i - 4], dates[i - 13]]          # 2 and 4 days ago, 13 days ago
    panel.loc[s_idx[panel.loc[s_idx, "Date"].isin(gap_days)], "Price"] = np.nan

    feats = one_series(build_features(panel, with_target=False))
    row, p = feats.loc[i], feats["Price"]
    blank = lambda v: None if np.isnan(v) else v
    app = features_from_inputs("Carrot", "Dambulla", "Wholesale", row["Date"].date(),
                               last7=[blank(v) for v in p[i - 6:i + 1]],
                               price_13=blank(p[i - 13]), price_27=blank(p[i - 27]))
    num_no_other = [f for f in NUM if f not in ("r_other_mkt", "r_other_type")]
    np.testing.assert_allclose(app.iloc[0][num_no_other].to_numpy(dtype=float),
                               row[num_no_other].to_numpy(dtype=float), rtol=1e-9, equal_nan=True)


def test_app_works_with_only_todays_price():
    row = features_from_inputs("Carrot", "Dambulla", "Wholesale", date(2026, 12, 6),
                               last7=[None] * 6 + [250])
    assert row.shape == (1, len(FEATURES))
    assert np.isnan(row["r_lag1"].iloc[0]) and row["r_m4w"].iloc[0] == 0


GOOD = dict(item="Carrot", market="Dambulla", ptype="Wholesale", date=date(2026, 4, 20),
            last7=[200, 210, 205, 220, 215, 230, 225], price_13=190, price_27=180)


def test_app_accepts_good_inputs_and_optional_prices():
    assert features_from_inputs(**GOOD).shape == (1, len(FEATURES))
    row = features_from_inputs(**GOOD, other_market=0, other_type=None)
    assert np.isnan(row["r_other_mkt"].iloc[0]) and np.isnan(row["r_other_type"].iloc[0])


@pytest.mark.parametrize("change", [
    {"item": "Mango"},
    {"market": "Colombo"},
    {"ptype": "Farm gate"},
    {"last7": [200, 210, 205, 220, 215, 230]},          # only 6 prices
    {"last7": [200, 210, 205, 220, 215, 230, 0]},       # today's price missing
    {"last7": [200, 210, 205, -5, 215, 230, 225]},      # a negative price
    {"price_13": float("nan")},
    {"price_27": 50_000},                               # far above any real price
])
def test_app_rejects_bad_inputs(change):
    with pytest.raises(ValueError):
        features_from_inputs(**{**GOOD, **change})


@pytest.mark.skipif(not CLEAN_CSV.exists(), reason="clean data file not present")
def test_clean_data_contract():
    """The published clean file must keep the shape and rules from the cleaning step."""
    df = pd.read_csv(CLEAN_CSV, parse_dates=["Date"])
    assert list(df.columns) == ["Date", "Item", "Type", "Market", "Price"]
    assert df["Item"].nunique() == 15
    assert set(df["Market"]) == {"Dambulla", "Pettah"}
    assert set(df["Type"]) == {"Retail", "Wholesale"}
    assert not df.duplicated(["Date", "Item", "Type", "Market"]).any()
    prices = df["Price"].dropna()
    assert (prices >= 5).all(), "zero or impossibly low prices should have been set to missing"


MODEL_META = Path(__file__).resolve().parents[1] / "models" / "model_meta.json"


@pytest.mark.skipif(not MODEL_META.exists(), reason="no saved model yet")
def test_saved_model_loads_and_forecasts():
    """The saved model must load through src/predict.py and give a sensible forecast."""
    from src.predict import Forecaster

    fc = Forecaster()
    assert fc.meta["quality_gate"]["passed"]
    X = features_from_inputs(**GOOD, other_market=230, other_type=260)
    price, lo, hi = fc.price_range(X, GOOD["last7"][-1], GOOD["item"])
    assert np.isfinite(price) and lo < price < hi
    assert 0.5 * GOOD["last7"][-1] < price < 2 * GOOD["last7"][-1]
