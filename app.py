"""Sri Lanka vegetable price outlook (CM3720 ML assignment, Gemini De Silva, 235512R).

Run from the repo root:  streamlit run app.py
"""
from datetime import timedelta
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
GREEN, AMBER, INK, MUTED = "#1E7A46", "#C2410C", "#17251B", "#5B6B5F"

st.set_page_config(page_title="Sri Lanka Vegetable Price Outlook", layout="centered",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
  #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
  .block-container {padding-top: 1.2rem; max-width: 920px;}
  .band, .band h1, .verdict, .note, .foot {font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;}
  .band {background: #17402A; color: #F4F7F1; border-radius: 16px; padding: 22px 26px; margin-bottom: 18px;}
  .band h1 {color: #FFFFFF; font-size: 1.65rem; margin: 0 0 4px 0; padding: 0;}
  .band p {color: #CFE3D3; margin: 0; font-size: 0.95rem;}
  .verdict {font-size: 1.25rem; font-weight: 700; margin: 4px 0 2px 0;}
  .note {color: #5B6B5F; font-size: 0.88rem;}
  .foot {color: #5B6B5F; font-size: 0.82rem; margin-top: 28px; border-top: 1px solid #D3DFCE; padding-top: 10px;}
</style>
""", unsafe_allow_html=True)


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
DATA_END = pd.Timestamp(meta["data_end"])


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


def verdict(change):
    if change > 5:
        return ("Prices are likely to rise.",
                "Sellers may get more by waiting a few days. Buyers should buy soon.")
    if change < -5:
        return ("Prices are likely to fall.",
                "Sellers should sell soon. Buyers may save by waiting a few days.")
    return ("Prices look steady.", "There is no need to rush or to wait.")


def how_sure(item):
    err = meta["item_mape"].get(item, 99)
    level = "High" if err < 10 else "Medium" if err < 16 else "Low"
    return level, err


def result_card(item, p0, pred, lo, hi, today_label):
    change = (pred / p0 - 1) * 100
    diff = pred - p0
    head, tip = verdict(change)
    with st.container(border=True):
        st.markdown(f'<div class="verdict">{head}</div><div>{tip}</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric(today_label, f"Rs {p0:,.0f}")
        c2.metric("Expected, next 1½ weeks", f"Rs {pred:,.0f}",
                  f"{'+' if diff >= 0 else '-'}Rs {abs(diff):,.0f} ({change:+.1f}%)", delta_color="off")
        c3.metric("Likely between", f"Rs {lo:,.0f} – {hi:,.0f}")
        level, err = how_sure(item)
        st.markdown(f'<div class="note">Prices per kg. How sure: <b>{level}</b> — for {item.lower()}, '
                    f'forecasts are usually within about {err:.0f}%.</div>', unsafe_allow_html=True)


def outlook_chart(s, p0, pred, lo, hi):
    """Last 3 months of prices, then the next 1½ weeks: expected average (line) and likely range (band)."""
    last_date = s["Date"].iloc[-1]
    hist = s[s["Date"] > last_date - timedelta(days=92)]
    end = last_date + timedelta(days=10)          # 7 market days is about 10 calendar days
    fig = go.Figure()
    fig.add_shape(type="rect", x0=last_date, x1=end, y0=lo, y1=hi, line_width=0,
                  fillcolor="rgba(30,122,70,0.16)", layer="below")
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Price"], mode="lines", line=dict(color=GREEN, width=2),
                             name="Price", hovertemplate="%{x|%d %b %Y}<br>Rs %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[last_date, end], y=[pred, pred], mode="lines",
                             line=dict(color=AMBER, width=3), name="Expected average",
                             hovertemplate="Expected average: Rs %{y:,.0f}<extra></extra>"))
    fig.add_vline(x=last_date, line_dash="dot", line_color=MUTED, line_width=1)
    fig.add_annotation(x=last_date, y=1.02, yref="paper", text="Latest price", showarrow=False,
                       font=dict(color=MUTED, size=12), xanchor="center", yanchor="bottom")
    fig.add_annotation(x=end, y=pred, text=f"<b>Rs {pred:,.0f}</b><br>expected", showarrow=False,
                       xanchor="left", xshift=6, font=dict(color=AMBER, size=12))
    fig.add_annotation(x=end, y=hi, text=f"likely range<br>Rs {lo:,.0f} – {hi:,.0f}", showarrow=False,
                       xanchor="left", yanchor="top", xshift=6, font=dict(color=GREEN, size=11))
    fig.update_layout(height=340, showlegend=False, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=8, r=90, t=28, b=8), font=dict(family="Plus Jakarta Sans, sans-serif"),
                      yaxis=dict(title="Rs per kg", gridcolor="#E5ECE2", zeroline=False),
                      xaxis=dict(gridcolor="#F0F4EE", range=[hist["Date"].min(), end + timedelta(days=2)]))
    return fig


# ---------------- Header and choices ----------------
st.markdown(f"""
<div class="band">
  <h1>Sri Lanka Vegetable Price Outlook</h1>
  <p>Where prices are heading at Dambulla and Pettah over the next 1½ weeks · prices up to {DATA_END:%d %B %Y}</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.3, 1, 1])
item = c1.selectbox("Vegetable", ITEMS, index=ITEMS.index("Carrot"))
market = c2.radio("Market", ["Dambulla", "Pettah"], horizontal=True)
ptype = c3.radio("Price", ["Wholesale", "Retail"], horizontal=True,
                 help="Wholesale is the bulk price traders pay. Retail is the price in shops.")

result = latest_forecast(item, market, ptype)
tab1, tab2 = st.tabs(["Forecast", "Enter your own prices"])

# ---------------- Tab 1: forecast from the latest prices ----------------
with tab1:
    if result is None:
        st.warning(f"No {ptype.lower()} prices for {item.lower()} at {market}. Please choose another option.")
    else:
        s, p0, pred, lo, hi = result
        last_date = s["Date"].iloc[-1]
        result_card(item, p0, pred, lo, hi, f"Price on {last_date:%d %b}")
        if (DATA_END - last_date).days > 30:
            st.caption(f"The last price we have for this is from {last_date:%d %B %Y}, "
                       "so the forecast is for the days after that.")
        st.plotly_chart(outlook_chart(s, p0, pred, lo, hi), width="stretch",
                        config={"displayModeBar": False})

        other = "Pettah" if market == "Dambulla" else "Dambulla"
        r2 = latest_forecast(item, other, ptype)
        if r2 is not None:
            gap = r2[2] - pred
            if abs(gap) < 1:
                st.markdown(f"At **{other}**, the expected price is about the same.")
            else:
                st.markdown(f"At **{other}**, the expected price is **Rs {r2[2]:,.0f}**, "
                            f"Rs {abs(gap):,.0f} {'higher' if gap > 0 else 'lower'} than at {market}.")

# ---------------- Tab 2: forecast from prices the user enters ----------------
with tab2:
    if result is None:
        st.warning(f"No {ptype.lower()} prices for {item.lower()} at {market}. Please choose another option.")
    else:
        s = result[0]
        prices = s["Price"].tolist()
        last_day = s["Date"].iloc[-1]
        back = lambda n: float(prices[-1 - n]) if len(prices) > n else float(prices[0])
        other_m = "Pettah" if market == "Dambulla" else "Dambulla"
        other_t = "Retail" if ptype == "Wholesale" else "Wholesale"

        def price_on(m, t):
            hit = feats[(feats["Item"] == item) & (feats["Market"] == m) & (feats["Type"] == t)
                        & (feats["Date"] == last_day)]
            return float(hit["Price"].iloc[0]) if len(hit) else 0.0

        st.markdown(f"Type today's {ptype.lower()} price of {item.lower()} at {market}. "
                    "Earlier prices are already filled in from the latest data.")
        with st.form("manual"):
            today = st.number_input("Today's price (Rs per kg)", min_value=1.0, max_value=10_000.0,
                                    value=back(0), step=5.0, format="%.0f")
            with st.expander("Earlier prices and the other market (optional)"):
                st.caption("Count only days the market was open.")
                g = st.columns(4)
                names = ["Yesterday", "2 days ago", "3 days ago", "4 days ago", "5 days ago", "6 days ago",
                         "3 weeks ago", "6 weeks ago"]
                lags = [1, 2, 3, 4, 5, 6, 13, 27]
                vals = {n: g[i % 4].number_input(n, min_value=1.0, max_value=10_000.0, value=back(l), step=5.0,
                                                 format="%.0f")
                        for i, (n, l) in enumerate(zip(names, lags))}
                h = st.columns(3)
                om = h[0].number_input(f"{other_m} today", min_value=0.0, max_value=10_000.0,
                                       value=price_on(other_m, ptype), step=5.0, format="%.0f",
                                       help="0 means unknown")
                ot = h[1].number_input(f"{other_t} today", min_value=0.0, max_value=10_000.0,
                                       value=price_on(market, other_t), step=5.0, format="%.0f",
                                       help="0 means unknown")
                d = h[2].date_input("Date", value=last_day.date())
            submitted = st.form_submit_button("Get forecast", type="primary")

        if submitted:
            last7 = [vals["6 days ago"], vals["5 days ago"], vals["4 days ago"], vals["3 days ago"],
                     vals["2 days ago"], vals["Yesterday"], today]
            try:
                X = features_from_inputs(item, market, ptype, d, last7, vals["3 weeks ago"],
                                         vals["6 weeks ago"], om or None, ot or None)
            except ValueError as e:
                st.error(f"Please check the prices. {e}")
            else:
                mp, mlo, mhi = fc.price_range(X, today, item)
                result_card(item, today, mp, mlo, mhi, "Today's price")

# ---------------- Footer ----------------
st.markdown(f"""
<div class="foot">
  Data: Central Bank of Sri Lanka daily price reports (<a href="{DATASET_URL}">dataset</a>).
  Forecasts come from a machine learning model and can miss sudden changes caused by weather or supply problems.
  <a href="{REPO_URL}">Source code</a> · CM3720 Machine Learning · Gemini De Silva (235512R)
</div>
""", unsafe_allow_html=True)
