"""Sri Lanka vegetable price outlook (CM3720 ML assignment, Gemini De Silva, 235512R).

Farmers and traders type in recent prices and get the expected average price for the
next 7 market days, with a likely range.

Run from the repo root:  streamlit run app.py
"""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import ITEMS, features_from_inputs
from src.predict import Forecaster

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "vegetable_prices_clean.csv"
DATASET_URL = "https://huggingface.co/datasets/Gemini02/sri-lanka-vegetable-prices"
REPO_URL = "https://github.com/Gemini0208/veg-price-forecast"
GREEN, AMBER, MUTED = "#1E7A46", "#C2410C", "#5B6B5F"
DAYS = ["6 days ago", "5 days ago", "4 days ago", "3 days ago", "2 days ago", "Yesterday"]

st.set_page_config(page_title="Sri Lanka Vegetable Price Outlook", layout="centered",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
  #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
  .block-container {padding-top: 1.2rem; max-width: 860px;}
  .band, .band h1, .verdict, .note, .foot {font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;}
  .band {background: #17402A; color: #F4F7F1; border-radius: 16px; padding: 22px 26px; margin-bottom: 18px;}
  .band h1 {color: #FFFFFF; font-size: 1.65rem; margin: 0 0 4px 0; padding: 0;}
  .band p {color: #CFE3D3; margin: 0; font-size: 0.95rem;}
  .verdict {font-size: 1.3rem; font-weight: 700; margin: 2px 0 2px 0;}
  .note {color: #5B6B5F; font-size: 0.88rem;}
  button[data-testid="stNumberInputStepUp"], button[data-testid="stNumberInputStepDown"] {display: none;}
  .foot {color: #5B6B5F; font-size: 0.82rem; margin-top: 28px; border-top: 1px solid #D3DFCE; padding-top: 10px;}
</style>
""", unsafe_allow_html=True)


# ---------------- Loading (cached, so it runs once per server start) ----------------
@st.cache_resource
def load_model():
    return Forecaster(ROOT / "models")


@st.cache_resource
def load_examples():
    """Latest real prices per series, used only by the "Use example prices" button."""
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"]).dropna(subset=["Price"])
    return data.sort_values("Date")


fc = load_model()
meta = fc.meta
examples = load_examples()


# ---------------- Helpers ----------------
def fill_example(item, market, ptype):
    """Put the latest real prices for this choice into the input boxes."""
    s = examples[(examples["Item"] == item) & (examples["Market"] == market) & (examples["Type"] == ptype)]
    p = s["Price"].tolist()
    if not p:
        return
    back = lambda n: float(p[-1 - n]) if len(p) > n else None
    st.session_state["today"] = back(0)
    for i, name in enumerate(DAYS):
        st.session_state[name] = back(6 - i)
    st.session_state["3 weeks ago"] = back(13)
    st.session_state["6 weeks ago"] = back(27)
    day = s["Date"].iloc[-1]
    other_m = "Pettah" if market == "Dambulla" else "Dambulla"
    other_t = "Retail" if ptype == "Wholesale" else "Wholesale"
    for key, m, t in [("other_market", other_m, ptype), ("other_type", market, other_t)]:
        hit = examples[(examples["Item"] == item) & (examples["Market"] == m) & (examples["Type"] == t)
                       & (examples["Date"] == day)]
        st.session_state[key] = float(hit["Price"].iloc[0]) if len(hit) else None
    st.session_state["day"] = day.date()


def verdict(change):
    if change > 5:
        return ("Prices are likely to rise.",
                "Sellers may get more by waiting a few days. Buyers should buy soon.")
    if change < -5:
        return ("Prices are likely to fall.",
                "Sellers should sell soon. Buyers may save by waiting a few days.")
    return ("Prices look steady.", "There is no need to rush or to wait.")


def result_card(item, p0, pred, lo, hi, n_known):
    change = (pred / p0 - 1) * 100
    diff = pred - p0
    head, tip = verdict(change)
    with st.container(border=True):
        st.markdown(f'<div class="verdict">{head}</div><div>{tip}</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Today", f"Rs {p0:,.0f}", help="The price you entered, in rupees per kg.")
        c2.metric("Expected, next 1½ weeks", f"Rs {pred:,.0f}",
                  f"{'+' if diff >= 0 else '-'}Rs {abs(diff):,.0f} ({change:+.1f}%)", delta_color="off",
                  help="The average price expected over the next 7 days the market is open (about 1½ weeks), "
                       "in rupees per kg. It is not the price on each day: daily prices will still go up and "
                       "down. Sudden weather or supply problems can change prices quickly.")
        level_words = {75: "3 times out of 4", 80: "4 times out of 5", 90: "9 times out of 10"}
        how_often = level_words.get(meta["range_level_pct"], f"{meta['range_level_pct']}% of the time")
        c3.metric("Likely between", f"Rs {lo:,.0f} – {hi:,.0f}",
                  help=f"When we tested the model on 2025–2026 prices, the real average price was inside this "
                       f"range {how_often} ({meta['range_coverage_test_pct']:.0f}% of the time).")
        err = meta["item_mape"].get(item, 99)
        if n_known >= 5:
            level = "High" if err < 10 else "Medium" if err < 16 else "Low"
            why = (f"For {item.lower()}, forecasts were off by about {err:.0f}% on average when tested on "
                   "2025–2026 prices. High means under 10%, Medium 10–16%, Low over 16%.")
        else:
            level = "Low"
            why = ("You entered fewer than 5 of the last 7 days' prices. Add more earlier prices for a more "
                   "reliable forecast.")
        st.markdown(f"How sure: **{level}**", help=why)


def result_chart(last7, pred, lo, hi):
    """The prices typed in (left), then the next 7 market days: expected average and likely range (right)."""
    xs = list(range(-6, 1))
    ys = [v if v else None for v in last7]
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, x1=7, y0=lo, y1=hi, line_width=0,
                  fillcolor="rgba(30,122,70,0.16)", layer="below")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", connectgaps=True,
                             line=dict(color=GREEN, width=2.5), marker=dict(size=8, color=GREEN),
                             hovertemplate="Rs %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 7], y=[pred, pred], mode="lines", line=dict(color=AMBER, width=3),
                             hovertemplate="Expected average: Rs %{y:,.0f}<extra></extra>"))
    fig.add_vline(x=0, line_dash="dot", line_color=MUTED, line_width=1)
    fig.add_annotation(x=7, y=pred, text=f"<b>Rs {pred:,.0f}</b><br>average", showarrow=False,
                       xanchor="left", xshift=6, font=dict(color=AMBER, size=12))
    fig.add_annotation(x=7, y=hi, text=f"likely range<br>Rs {lo:,.0f} – {hi:,.0f}", showarrow=False,
                       xanchor="left", yanchor="top", xshift=6, font=dict(color=GREEN, size=11))
    fig.add_annotation(x=-3, y=1.04, yref="paper", text="Prices you entered", showarrow=False,
                       font=dict(color=MUTED, size=12))
    fig.add_annotation(x=3.5, y=1.04, yref="paper", text="Next 1½ weeks", showarrow=False,
                       font=dict(color=MUTED, size=12))
    known = [v for v in ys if v] + [lo, hi]
    pad = (max(known) - min(known)) * 0.12 + 1
    fig.update_layout(height=320, showlegend=False, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=8, r=100, t=34, b=8), font=dict(family="Plus Jakarta Sans, sans-serif"),
                      yaxis=dict(title="Rs per kg", gridcolor="#E5ECE2", zeroline=False,
                                 range=[min(known) - pad, max(known) + pad]),
                      xaxis=dict(tickvals=[-6, -3, 0, 7], ticktext=["6 days ago", "3 days ago", "Today", "+7 market days"],
                                 range=[-6.4, 7.3], gridcolor="#F0F4EE"))
    return fig


# ---------------- Page ----------------
st.markdown("""
<div class="band">
  <h1>Sri Lanka Vegetable Price Outlook</h1>
  <p>Enter recent prices to see where the price is heading over the next 1½ weeks at Dambulla or Pettah.</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.3, 1, 1])
item = c1.selectbox("Vegetable", ITEMS, index=ITEMS.index("Carrot"))
market = c2.radio("Market", ["Dambulla", "Pettah"], horizontal=True)
ptype = c3.radio("Price", ["Wholesale", "Retail"], horizontal=True,
                 help="Wholesale is the bulk price traders pay. Retail is the price in shops.")
other_m = "Pettah" if market == "Dambulla" else "Dambulla"
other_t = "Retail" if ptype == "Wholesale" else "Wholesale"

st.button("Use example prices", on_click=fill_example, args=(item, market, ptype),
          help="Fills the boxes with real prices from the dataset, to try the app quickly.")

# empty boxes at the start; "Use example prices" fills them through session state
for key in ["today", *DAYS, "3 weeks ago", "6 weeks ago", "other_market", "other_type"]:
    st.session_state.setdefault(key, None)
st.session_state.setdefault("day", date.today())

price = dict(min_value=1.0, max_value=10_000.0, step=5.0, format="%.0f", placeholder="Rs")
with st.form("prices"):
    today = st.number_input(f"Today's {ptype.lower()} price at {market} (Rs per kg)", key="today",
                            help="This is the only price you must fill in.", **price)
    st.markdown("**Earlier prices**", help="Prices on the last 6 days the market was open (skip holidays). "
                "Fill in what you know. The more you add, the better the forecast.")
    g = st.columns(6)
    earlier = {name: g[i].number_input(name, key=name, **price) for i, name in enumerate(reversed(DAYS))}
    with st.expander("More prices (optional)"):
        h = st.columns(2)
        p13 = h[0].number_input("About 3 weeks ago", key="3 weeks ago",
                                help="The price 13 market days ago.", **price)
        p27 = h[1].number_input("About 6 weeks ago", key="6 weeks ago",
                                help="The price 27 market days ago.", **price)
        k = st.columns(3)
        om = k[0].number_input(f"{ptype} at {other_m} today", key="other_market",
                               help=f"Today's {ptype.lower()} price at the other market, if you know it. "
                                    "This helps the forecast the most.", **price)
        ot = k[1].number_input(f"{other_t} at {market} today", key="other_type",
                               help=f"Today's {other_t.lower()} price at {market}, if you know it.", **price)
        day = k[2].date_input("Date", key="day", help="Used for the time of year. Leave it as today.")
    submitted = st.form_submit_button("Get forecast", type="primary")

if submitted:
    if not today:
        st.error("Please enter today's price.")
    else:
        last7 = [earlier[n] for n in DAYS] + [today]
        try:
            X = features_from_inputs(item, market, ptype, day, last7, p13, p27, om, ot)
        except ValueError as e:
            st.error(f"Please check the prices. {e}")
        else:
            pred, lo, hi = fc.price_range(X, today, item)
            result_card(item, today, pred, lo, hi, n_known=sum(1 for v in last7 if v))
            st.plotly_chart(result_chart(last7, pred, lo, hi), width="stretch", config={"displayModeBar": False})

st.markdown(f"""
<div class="foot">
  Forecasts from a machine learning model trained on Central Bank of Sri Lanka daily prices ·
  <a href="{DATASET_URL}">Dataset</a> · <a href="{REPO_URL}">Source code</a>
</div>
""", unsafe_allow_html=True)
