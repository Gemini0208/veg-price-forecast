"""Sri Lanka vegetable price forecaster (CM3720 ML assignment, Gemini De Silva, 235512R).

Run from the repo root:  streamlit run app.py
"""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import ITEMS, build_features, features_from_inputs
from src.predict import Forecaster

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "vegetable_prices_clean.csv"
DATASET_URL = "https://huggingface.co/datasets/Gemini02/sri-lanka-vegetable-prices"
REPO_URL = "https://github.com/Gemini0208/veg-price-forecast"
TYPE_LABEL = {"Wholesale": "Wholesale (bulk price)", "Retail": "Retail (shop price)"}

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
    """Forecast from the last recorded price of a series. Returns None if there are no prices."""
    s = series(item, market, ptype)
    if s.empty:
        return None
    last = s.iloc[[-1]]
    p0 = float(last["Price"].iloc[0])
    pred, lo, hi = fc.price_range(last, p0, item)
    return s, p0, pred, lo, hi


def how_sure(item):
    """How sure the model is for this vegetable, from its average error on 2025-26 test data."""
    err = meta["item_mape"].get(item, 99)
    if err < 10:
        return "High", err
    if err < 16:
        return "Medium", err
    return "Low", err


def trend_words(change):
    if change > 15:
        return "go up a lot"
    if change > 5:
        return "go up"
    if change < -15:
        return "go down a lot"
    if change < -5:
        return "go down"
    return "stay about the same"


def advice(change):
    """Simple advice for sellers and buyers."""
    if change > 5:
        return ("**If you are selling:** waiting a few days may get you a better price, "
                "but only if your vegetables will stay fresh.\n\n"
                "**If you are buying:** buy soon. It will probably cost more later.")
    if change < -5:
        return ("**If you are selling:** sell soon. The price will probably drop.\n\n"
                "**If you are buying:** wait a few days if you can. It will probably be cheaper.")
    return ("**If you are selling or buying:** the price should stay about the same, "
            "so there is no need to rush or to wait.")


def show_result(item, market, ptype, p0, pred, lo, hi, now_label, when):
    change = (pred / p0 - 1) * 100
    diff = pred - p0
    level, err = how_sure(item)

    st.markdown(f"### The price will probably **{trend_words(change)}**.")
    st.markdown(f"{item} ({ptype.lower()}, {market}) was **Rs {p0:,.0f} per kg** {when}. Over the next "
                f"1½ weeks, it will probably cost about **Rs {pred:,.0f} per kg** on average.")

    c1, c2, c3 = st.columns(3)
    c1.metric(now_label, f"Rs {p0:,.0f}/kg")
    c2.metric("Next 1½ weeks (average)", f"Rs {pred:,.0f}/kg",
              f"{'+' if diff >= 0 else '-'}Rs {abs(diff):,.0f} ({change:+.1f}%)", delta_color="off")
    c3.metric("Likely price range", f"Rs {lo:,.0f} – {hi:,.0f}")

    st.info(advice(change))
    st.markdown(f"**How sure is this?** {level}. For {item.lower()}, our forecasts were off by about "
                f"{err:.0f}% on average when we tested them on 2025–2026 prices.")
    st.caption(f"The real price fell inside the likely range about {meta['range_coverage_test_pct']:.0f} "
               "times out of 100 in our tests. \"Next 1½ weeks\" means the next 7 days the market is open. "
               "This is a guide, not a promise: heavy rain, floods or transport problems can change "
               "prices suddenly.")


# ---------------- Sidebar ----------------
st.sidebar.title("🥕 Vegetable Price Forecaster")
st.sidebar.write("See where vegetable prices are going at the Dambulla and Pettah markets.")
item = st.sidebar.selectbox("1. Choose a vegetable", ITEMS, index=ITEMS.index("Carrot"))
market = st.sidebar.radio("2. Choose a market", ["Dambulla", "Pettah"])
ptype = st.sidebar.radio("3. Choose a price type", ["Wholesale", "Retail"], format_func=TYPE_LABEL.get,
                         help="Wholesale is the bulk price that traders pay. Retail is the price in shops.")
st.sidebar.caption(f"Prices come from the Central Bank of Sri Lanka's daily reports, up to "
                   f"{pd.Timestamp(meta['data_end']):%d %B %Y}. [Dataset]({DATASET_URL}) · [Code]({REPO_URL})")
st.sidebar.caption("CM3720 Machine Learning · Gemini De Silva (235512R)")

st.title(f"{item} · {market} · {ptype}")
with st.expander("How to use this app"):
    st.markdown("1. Choose a vegetable, a market and a price type on the left.\n"
                "2. **Price forecast** shows where the price is going over the next 1½ weeks.\n"
                "3. **Try your own prices** lets you type in today's prices and get a new forecast.\n"
                "4. **Dambulla or Pettah?** shows which market should pay more.\n"
                "5. **How accurate is it?** shows how well the forecasts did in our tests.")

tab1, tab2, tab3, tab4 = st.tabs(["Price forecast", "Try your own prices", "Dambulla or Pettah?",
                                  "How accurate is it?"])

result = latest_forecast(item, market, ptype)

# ---------------- Tab 1: forecast from the latest data ----------------
with tab1:
    if result is None:
        st.warning(f"We have no prices for {item.lower()} ({ptype.lower()}) at {market}, "
                   "so we cannot make a forecast. Please choose another option.")
    else:
        s, p0, pred, lo, hi = result
        last_date = s["Date"].iloc[-1]
        show_result(item, market, ptype, p0, pred, lo, hi, f"Price on {last_date:%d %b %Y}",
                    f"on {last_date:%d %B %Y}, the latest price we have")
        if (feats["Date"].max() - last_date).days > 30:
            st.warning(f"Note: the last price we have for this is from {last_date:%d %B %Y}. "
                       "So this forecast is for the days after that date, not for today.")

        st.markdown("#### Price in the last 4 months")
        hist = s.tail(120)
        future_x = last_date + timedelta(days=10)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Price"], mode="lines", name="Real price"))
        fig.add_trace(go.Scatter(x=[last_date, future_x], y=[p0, pred], mode="lines+markers",
                                 name="Forecast", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=[future_x, future_x], y=[lo, hi], mode="lines",
                                 name="Likely range", line=dict(width=8), opacity=0.35))
        fig.update_layout(height=400, yaxis_title="Rs per kg", margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")

# ---------------- Tab 2: forecast from prices the user types in ----------------
with tab2:
    st.markdown("Type in the prices you know (Rs per kg), then press **Get forecast**. "
                "The boxes already show the latest real prices, so you only need to change what is different.")
    s_all = result[0] if result is not None else pd.DataFrame({"Price": [100.0]})
    prices = s_all["Price"].tolist()
    last7_default = ([prices[0]] * 7 + prices)[-7:]
    p13_default = float(prices[-14]) if len(prices) >= 14 else float(last7_default[0])
    p27_default = float(prices[-28]) if len(prices) >= 28 else float(last7_default[0])
    other_m = "Pettah" if market == "Dambulla" else "Dambulla"
    other_t = "Retail" if ptype == "Wholesale" else "Wholesale"

    # start from the last day in the data, so the boxes reproduce the "Price forecast" tab
    default_day = s_all["Date"].iloc[-1] if result is not None else pd.Timestamp(date.today())

    def price_on(day, m, t):
        hit = feats[(feats["Item"] == item) & (feats["Market"] == m) & (feats["Type"] == t) & (feats["Date"] == day)]
        return float(hit["Price"].iloc[0]) if len(hit) else 0.0

    with st.form("manual"):
        d = st.date_input("Today's date", value=default_day.date())
        st.markdown(f"**{item} ({ptype.lower()}) at {market}, on the last 7 days the market was open**")
        cols = st.columns(7)
        labels = ["6 days ago", "5 days ago", "4 days ago", "3 days ago", "2 days ago", "Yesterday", "Today"]
        last7 = [cols[i].number_input(labels[i], min_value=1.0, max_value=10_000.0,
                                      value=float(last7_default[i]), step=10.0)
                 for i in range(7)]
        st.caption("Count only the days the market was open. Skip holidays.")
        st.markdown("**Older prices**")
        c1, c2 = st.columns(2)
        p13 = c1.number_input("About 3 weeks ago (13 market days ago)", min_value=1.0, max_value=10_000.0,
                              value=p13_default, step=10.0)
        p27 = c2.number_input("About 6 weeks ago (27 market days ago)", min_value=1.0, max_value=10_000.0,
                              value=p27_default, step=10.0)
        st.markdown("**Other prices today (if you know them, they make the forecast better)**")
        c3, c4 = st.columns(2)
        om = c3.number_input(f"{ptype} price at {other_m} today (leave 0 if you don't know)",
                             min_value=0.0, max_value=10_000.0, value=price_on(default_day, other_m, ptype),
                             step=10.0)
        ot = c4.number_input(f"{other_t} price at {market} today (leave 0 if you don't know)",
                             min_value=0.0, max_value=10_000.0, value=price_on(default_day, market, other_t),
                             step=10.0)
        submitted = st.form_submit_button("Get forecast", type="primary")

    if submitted:
        try:
            X = features_from_inputs(item, market, ptype, d, last7, p13, p27, om or None, ot or None)
        except ValueError as e:
            st.error(f"Some prices don't look right. Please check them. ({e})")
        else:
            mp, mlo, mhi = fc.price_range(X, last7[-1], item)
            show_result(item, market, ptype, last7[-1], mp, mlo, mhi, "Today's price", "today")

# ---------------- Tab 3: compare the two markets ----------------
with tab3:
    rows = []
    for m in ["Dambulla", "Pettah"]:
        r = latest_forecast(item, m, ptype)
        if r is None:
            continue
        ms, mp0, mpred, mlo, mhi = r
        rows.append({"Market": m, "Price now (Rs/kg)": round(mp0), "Next 1½ weeks (Rs/kg)": round(mpred),
                     "Likely range (Rs/kg)": f"{mlo:,.0f} – {mhi:,.0f}",
                     "Last price on": f"{ms['Date'].iloc[-1]:%d %b %Y}"})
    if len(rows) < 2:
        st.warning(f"We need {ptype.lower()} prices for {item.lower()} at both markets to compare them, "
                   "and one market has none.")
    else:
        gap = rows[1]["Next 1½ weeks (Rs/kg)"] - rows[0]["Next 1½ weeks (Rs/kg)"]
        if abs(gap) < 1:
            st.markdown("### Both markets should pay about the same.")
            st.markdown(f"Over the next 1½ weeks, {item.lower()} ({ptype.lower()}) should cost about the same "
                        "at Dambulla and Pettah.")
        else:
            higher = "Pettah" if gap > 0 else "Dambulla"
            lower = "Dambulla" if gap > 0 else "Pettah"
            st.markdown(f"### {higher} should pay about Rs {abs(gap):,.0f} more per kg.")
            st.markdown(f"Over the next 1½ weeks, {item.lower()} ({ptype.lower()}) should cost about "
                        f"**Rs {abs(gap):,.0f} per kg more at {higher}** than at {lower}.")
            st.info(f"**If you are selling:** {higher} should give you a better price "
                    "(remember to count the cost of transport).\n\n"
                    f"**If you are buying:** {lower} should be cheaper.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Pettah is in Colombo, so prices there are often a little higher because of transport costs.")

# ---------------- Tab 4: how accurate is it? ----------------
with tab4:
    res = pd.DataFrame(meta["test_results"]).set_index("model")
    final, naive = res.loc[meta["final_model"]], res.loc["Naive (no change)"]
    better = (1 - final["MAE"] / naive["MAE"]) * 100

    st.markdown("### How accurate are the forecasts?")
    st.markdown("We tested the model on prices from **January 2025 to June 2026**. The model never saw "
                "these prices while it was learning, so this is a fair test.")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Our average mistake (about {final['MAPE_%']:.0f}% of the price)", f"Rs {final['MAE']:.0f} per kg")
    c2.metric(f"Simple guess \"price stays the same\" (about {naive['MAPE_%']:.0f}%)",
              f"Rs {naive['MAE']:.0f} per kg")
    c3.metric("Got \"up or down\" right", f"{final['Direction_%']:.0f} times out of 100")
    st.markdown(f"Our forecasts make **{better:.0f}% smaller mistakes** than just guessing that the price "
                "will stay the same.")

    st.markdown("#### How far off the forecasts were, for each vegetable")
    st.caption("A shorter bar means more accurate forecasts. Potatoes and onions keep well in storage, so "
               "their prices are steady and easy to forecast. Fresh vegetables like tomato and beans "
               "change fast and are harder.")
    err = pd.Series(meta["item_mape"]).sort_values()
    fig2 = go.Figure(go.Bar(x=err.values, y=err.index, orientation="h",
                            text=[f"{v:.0f}%" for v in err.values], textposition="outside"))
    fig2.update_layout(height=480, xaxis_title="Average mistake (% of the price)",
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig2, width="stretch")

    with st.expander("Technical details"):
        table = res.reset_index().rename(columns={
            "model": "Model", "MAE": "MAE (Rs/kg)", "RMSE": "RMSE (Rs/kg)", "MAPE_%": "MAPE (%)",
            "R2": "R²", "Direction_%": "Direction right (%)"}).round(2)
        table["Model"] = [f"{m} ← final" if m == meta["final_model"] else m for m in table["Model"]]
        table["Direction right (%)"] = table["Direction right (%)"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
        st.dataframe(table, hide_index=True, width="stretch")
        gate = meta["quality_gate"]
        st.caption(f"Final model: {meta['final_model']}, chosen over tuned CatBoost and a CatBoost + LightGBM "
                   "voting ensemble using 2024 data, and tuned with Optuna. It predicts the log ratio of the "
                   "average price over the next 7 market days to today's price. Quality check: on 2024 data "
                   f"its average error was Rs {gate['final_val_MAE']:.2f}, against Rs {gate['naive_val_MAE']:.2f} "
                   "for the simple guess.")
