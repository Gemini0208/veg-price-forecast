"""Sri Lanka vegetable price forecaster (CM3720 ML assignment, Gemini De Silva, 235512R).

Run from the repo root:  streamlit run app.py
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import ITEMS, build_features, features_from_inputs
from src.predict import Forecaster

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "vegetable_prices_clean.csv"
DATASET_URL = "https://huggingface.co/datasets/Gemini0208/sri-lanka-vegetable-prices"
REPO_URL = "https://github.com/Gemini0208/veg-price-forecast"

st.set_page_config(page_title="Sri Lanka Vegetable Price Forecaster", page_icon="🥕", layout="wide")


# ---------------- Loading (cached, so it runs once per server start) ----------------
@st.cache_resource
def load_model():
    return Forecaster(ROOT / "models")


@st.cache_resource  # one shared copy; the app only reads it
def load_features():
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    feats = build_features(data, with_target=False)
    return feats.dropna(subset=["Price"])


fc = load_model()
meta = fc.meta
feats = load_features()


# ---------------- Helpers ----------------
def series(item, market, ptype):
    s = feats[(feats["Item"] == item) & (feats["Market"] == market) & (feats["Type"] == ptype)]
    return s.reset_index(drop=True)


def latest_forecast(item, market, ptype):
    """Forecast from the last recorded price of a series. Returns None if the series is empty."""
    s = series(item, market, ptype)
    if s.empty:
        return None
    last = s.iloc[[-1]]
    p0 = float(last["Price"].iloc[0])
    pred, lo, hi = fc.price_range(last, p0, item)
    return s, p0, pred, lo, hi


def confidence(item):
    mape = meta["item_mape"].get(item, 99)
    if mape < 10:
        return "High", mape
    if mape < 16:
        return "Medium", mape
    return "Low", mape


def advice(change):
    if change > 5:
        return ("📈 Prices are expected to **rise**. Farmers: holding stock for a few days may pay, "
                "if storage allows. Buyers: buying now should be cheaper than later.")
    if change < -5:
        return ("📉 Prices are expected to **fall**. Farmers: selling sooner may pay. "
                "Buyers: waiting a few days should be cheaper.")
    return "➡️ Prices are expected to stay **roughly stable** (within ±5%)."


def show_result(item, p0, pred, lo, hi, label_today):
    change = (pred / p0 - 1) * 100
    conf, mape = confidence(item)
    c1, c2, c3 = st.columns(3)
    c1.metric(label_today, f"Rs {p0:,.0f}/kg")
    c2.metric("Forecast: average of next 7 market days", f"Rs {pred:,.0f}/kg", f"{change:+.1f}%")
    c3.metric("Likely range (80%)", f"Rs {lo:,.0f} – {hi:,.0f}")
    st.markdown(advice(change))
    st.caption(f"Model confidence for {item}: **{conf}** (average error on 2025–26 test data: {mape:.1f}%). "
               "7 market days is about a week and a half. The real price fell inside the 80% range "
               f"{meta['range_coverage_test_pct']:.0f}% of the time on test data.")


# ---------------- Sidebar ----------------
st.sidebar.title("🥕 Vegetable Price Forecaster")
st.sidebar.write("Forecasts the average price over the next 7 market days at Dambulla and Pettah.")
item = st.sidebar.selectbox("Vegetable", ITEMS, index=ITEMS.index("Carrot"))
market = st.sidebar.radio("Market", ["Dambulla", "Pettah"])
ptype = st.sidebar.radio("Price type", ["Wholesale", "Retail"])
st.sidebar.caption(f"Data: Central Bank of Sri Lanka daily price reports, via the vegetablesSriLanka "
                   f"package, up to {meta['data_end']}. [Dataset]({DATASET_URL}) · [Code]({REPO_URL})")
st.sidebar.caption("CM3720 Machine Learning · Gemini De Silva (235512R)")

st.title(f"{item} · {market} · {ptype}")
tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Enter today's prices", "Compare markets", "Model performance"])

result = latest_forecast(item, market, ptype)

# ---------------- Tab 1: forecast from the latest data ----------------
with tab1:
    if result is None:
        st.warning(f"There are no recorded prices for {item} ({ptype.lower()}) at {market}.")
    else:
        s, p0, pred, lo, hi = result
        last_date = s["Date"].iloc[-1]
        show_result(item, p0, pred, lo, hi, f"Last price ({last_date:%d %b %Y})")
        if (feats["Date"].max() - last_date).days > 30:
            st.info(f"The last recorded price for this series is from {last_date:%d %b %Y}, more than a month "
                    "before the end of the data, so this forecast is for the weeks after that date.")

        hist = s.tail(120)
        future_x = last_date + timedelta(days=10)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Price"], mode="lines", name="Actual price"))
        fig.add_trace(go.Scatter(x=[last_date, future_x], y=[p0, pred], mode="lines+markers",
                                 name="Forecast", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=[future_x, future_x], y=[lo, hi], mode="lines",
                                 name="80% range", line=dict(width=8), opacity=0.35))
        fig.update_layout(height=420, yaxis_title="Rs per kg", margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")

# ---------------- Tab 2: forecast from prices the user types in ----------------
with tab2:
    st.write("Type in recent prices (Rs/kg) to get a live forecast. The boxes start with the latest "
             "prices in the dataset for the vegetable, market and price type chosen on the left.")
    s_all = result[0] if result is not None else pd.DataFrame({"Price": [100.0]})
    prices = s_all["Price"].tolist()
    last7_default = ([prices[0]] * 7 + prices)[-7:]
    p13_default = float(prices[-14]) if len(prices) >= 14 else float(last7_default[0])
    p27_default = float(prices[-28]) if len(prices) >= 28 else float(last7_default[0])
    other_m = "Pettah" if market == "Dambulla" else "Dambulla"
    other_t = "Retail" if ptype == "Wholesale" else "Wholesale"

    # start from the last day in the data, so the defaults reproduce the Forecast tab
    default_day = s_all["Date"].iloc[-1] if result is not None else pd.Timestamp(date.today())

    def price_on(day, m, t):
        hit = feats[(feats["Item"] == item) & (feats["Market"] == m) & (feats["Type"] == t) & (feats["Date"] == day)]
        return float(hit["Price"].iloc[0]) if len(hit) else 0.0

    with st.form("manual"):
        d = st.date_input("Today's date", value=default_day.date())
        cols = st.columns(7)
        labels = ["6 days ago", "5 days ago", "4 days ago", "3 days ago", "2 days ago", "Yesterday", "Today"]
        last7 = [cols[i].number_input(labels[i], min_value=1.0, max_value=10_000.0,
                                      value=float(last7_default[i]), step=10.0)
                 for i in range(7)]
        st.caption("These are market days, so a holiday is skipped rather than counted as a day.")
        c1, c2 = st.columns(2)
        p13 = c1.number_input("Price 13 market days ago (about 3 weeks)", min_value=1.0, max_value=10_000.0,
                              value=p13_default, step=10.0)
        p27 = c2.number_input("Price 27 market days ago (about 6 weeks)", min_value=1.0, max_value=10_000.0,
                              value=p27_default, step=10.0)
        c3, c4 = st.columns(2)
        om = c3.number_input(f"Today's {ptype.lower()} price at {other_m} (optional, 0 = unknown)",
                             min_value=0.0, max_value=10_000.0, value=price_on(default_day, other_m, ptype),
                             step=10.0)
        ot = c4.number_input(f"Today's {other_t.lower()} price at {market} (optional, 0 = unknown)",
                             min_value=0.0, max_value=10_000.0, value=price_on(default_day, market, other_t),
                             step=10.0)
        submitted = st.form_submit_button("Forecast")

    if submitted:
        try:
            X = features_from_inputs(item, market, ptype, d, last7, p13, p27, om or None, ot or None)
        except ValueError as e:
            st.error(f"Please check the prices: {e}")
        else:
            mp, mlo, mhi = fc.price_range(X, last7[-1], item)
            show_result(item, last7[-1], mp, mlo, mhi, "Today's price")
            if not om or not ot:
                st.caption("Tip: adding the other market's and the other price type's price makes the "
                           "forecast more accurate. They are the model's most useful inputs.")

# ---------------- Tab 3: compare the two markets ----------------
with tab3:
    rows = []
    for m in ["Dambulla", "Pettah"]:
        r = latest_forecast(item, m, ptype)
        if r is None:
            continue
        ms, mp0, mpred, mlo, mhi = r
        rows.append({"Market": m, "Last price date": f"{ms['Date'].iloc[-1]:%d %b %Y}",
                     "Last price (Rs/kg)": round(mp0), "Forecast (Rs/kg)": round(mpred),
                     "Change": f"{(mpred / mp0 - 1) * 100:+.1f}%",
                     "80% range (Rs/kg)": f"{mlo:,.0f} – {mhi:,.0f}"})
    if len(rows) < 2:
        st.warning(f"Both markets need recorded {ptype.lower()} prices for {item} to compare them.")
    else:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        gap = rows[1]["Forecast (Rs/kg)"] - rows[0]["Forecast (Rs/kg)"]
        if abs(gap) < 1:
            st.markdown(f"Both markets are expected to pay about the same for {item.lower()} ({ptype.lower()}).")
        else:
            higher = "Pettah" if gap > 0 else "Dambulla"
            st.markdown(f"Over the next 7 market days, **{higher}** is expected to pay about "
                        f"**Rs {abs(gap):,.0f}/kg more** for {item.lower()} ({ptype.lower()}).")

# ---------------- Tab 4: model performance ----------------
with tab4:
    st.subheader("Test results (January 2025 – June 2026)")
    st.write("Scored on data the model never saw while it was trained or chosen. Lower MAE, RMSE and MAPE "
             "are better; higher direction accuracy is better.")
    res = pd.DataFrame(meta["test_results"]).rename(columns={
        "model": "Model", "MAE": "MAE (Rs/kg)", "RMSE": "RMSE (Rs/kg)", "MAPE_%": "MAPE (%)",
        "R2": "R²", "Direction_%": "Direction right (%)"})
    res["Model"] = [f"{m} ← final" if m == meta["final_model"] else m for m in res["Model"]]
    res = res.round(2)
    res["Direction right (%)"] = res["Direction right (%)"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    st.dataframe(res, hide_index=True, width="stretch")

    st.subheader("Average error by vegetable")
    err = pd.Series(meta["item_mape"]).sort_values()
    fig2 = go.Figure(go.Bar(x=err.values, y=err.index, orientation="h",
                            text=[f"{v:.1f}%" for v in err.values], textposition="outside"))
    fig2.update_layout(height=480, xaxis_title="Average error on 2025–26 (MAPE %)",
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig2, width="stretch")
    gate = meta["quality_gate"]
    st.caption(f"Model: {meta['final_model']}, chosen over tuned CatBoost and a CatBoost + LightGBM voting "
               "ensemble on the 2024 validation year, and tuned with Optuna. Target: log ratio of the "
               "next-7-market-day average price to today's price. Quality gate: validation MAE "
               f"Rs {gate['final_val_MAE']:.2f} vs Rs {gate['naive_val_MAE']:.2f} for the naive forecast. "
               "Stored vegetables (potato, onion) are easier to forecast than fresh ones (tomato, beans, "
               "green chilli).")
