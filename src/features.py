"""Feature engineering shared by the training notebook and the Streamlit app.

All price features are log ratios to today's price, so one model works for a
Rs 100 pumpkin and a Rs 1,000 bean, and for prices before and after the 2022 crisis.

Target: y = log(mean price of the next 7 market days / today's price).
The forecast price is today's price * exp(y_hat).
"""
import numpy as np
import pandas as pd

CAT_FEATURES = ["Item", "Market", "Type"]
LAGS = [1, 2, 3, 6, 13, 27]   # in market days
HORIZON = 7                   # forecast = mean price of the next 7 market days

# allowed input values (data contract for the app)
ITEMS = ["Beans", "Big Onion (Imp)", "Big Onion (Local)", "Brinjal", "Cabbage", "Carrot",
         "Green Chilli", "Lime", "Potato (Imp)", "Potato (Local)", "Pumpkin",
         "Red Onion (Imp)", "Red Onion (Local)", "Snake gourd", "Tomato"]
MARKETS = ["Dambulla", "Pettah"]
TYPES = ["Retail", "Wholesale"]
MAX_PRICE = 10_000  # Rs per kg; the highest price in the data is Rs 2,500

FEATURES = (CAT_FEATURES
            + ["month", "dow", "is_april", "is_december"]
            + [f"r_lag{l}" for l in LAGS]
            + ["r_rm7", "vol7", "r_m4w", "r_other_mkt", "r_other_type"])


def _swap_price(df, col, a, b):
    """Price of the same item on the same date in the other market (or other price type)."""
    keys = ["Date", "Item", "Type", "Market"]
    other = df[keys + ["Price"]].copy()
    other[col] = other[col].map({a: b, b: a})
    other = other.rename(columns={"Price": "other_price"})
    return df[keys].merge(other, on=keys, how="left")["other_price"].to_numpy()


def build_features(df, with_target=True):
    """Build features (and the target) from the clean data.

    df: columns Date, Item, Type, Market, Price, one row per series per market day.
    """
    df = df.sort_values(CAT_FEATURES + ["Date"]).reset_index(drop=True).copy()
    df["Date"] = pd.to_datetime(df["Date"])
    p0 = df["Price"]
    g = df.groupby(CAT_FEATURES, sort=False)["Price"]

    # past prices, as log ratios to today
    for l in LAGS:
        df[f"r_lag{l}"] = np.log(g.shift(l) / p0)

    # last 7 market days: level and volatility
    rm7 = g.transform(lambda s: s.rolling(7, min_periods=5).mean())
    sd7 = g.transform(lambda s: s.rolling(7, min_periods=5).std())
    df["r_rm7"] = np.log(rm7 / p0)
    df["vol7"] = sd7 / p0

    # monthly level: mean of today, 6, 13 and 27 market days ago
    m4w = pd.concat([p0, g.shift(6), g.shift(13), g.shift(27)], axis=1).mean(axis=1)
    df["r_m4w"] = np.log(m4w / p0)

    # same day, other market / other price type
    df["r_other_mkt"] = np.log(_swap_price(df, "Market", "Dambulla", "Pettah") / p0)
    df["r_other_type"] = np.log(_swap_price(df, "Type", "Retail", "Wholesale") / p0)

    # calendar
    df["month"] = df["Date"].dt.month
    df["dow"] = df["Date"].dt.dayofweek
    df["is_april"] = (df["month"] == 4).astype(int)
    df["is_december"] = (df["month"] == 12).astype(int)

    if with_target:
        # mean of the next 7 market days (t+1 ... t+7), at least 5 of them known
        future_mean = g.transform(
            lambda s: s[::-1].rolling(HORIZON, min_periods=5).mean()[::-1].shift(-1))
        df["target_price"] = future_mean
        df["y"] = np.log(future_mean / p0)
    return df


def _known(value):
    """True if a typed-in price was given. None, 0 and blank all mean "unknown"."""
    return value is not None and value != 0


def _check_price(name, value):
    if value is None or not np.isfinite(value) or value <= 0 or value > MAX_PRICE:
        raise ValueError(f"{name} must be a price between Rs 1 and Rs {MAX_PRICE:,}, got {value}")


def validate_inputs(item, market, ptype, last7, price_13=None, price_27=None,
                    other_market=None, other_type=None):
    """Reject inputs the model was never trained on, before they reach it.

    Only today's price (the last value of last7) is required; any other price may be
    None or 0, meaning unknown.
    """
    if item not in ITEMS:
        raise ValueError(f"Unknown vegetable: {item!r}")
    if market not in MARKETS:
        raise ValueError(f"Unknown market: {market!r}")
    if ptype not in TYPES:
        raise ValueError(f"Unknown price type: {ptype!r}")
    if len(last7) != 7:
        raise ValueError(f"last7 needs 7 prices, got {len(last7)}")
    _check_price("Today's price", last7[-1])
    for i, v in enumerate(last7[:-1]):
        if _known(v):
            _check_price(f"Price {6 - i} market days ago", v)
    for name, v in [("Price 13 market days ago", price_13), ("Price 27 market days ago", price_27),
                    ("Other market price", other_market), ("Other price type", other_type)]:
        if _known(v):
            _check_price(name, v)


def features_from_inputs(item, market, ptype, date, last7, price_13=None, price_27=None,
                         other_market=None, other_type=None):
    """One feature row from prices typed into the app.

    last7: prices of the last 7 market days, oldest first, today last. Only today's price is
    required; unknown prices (None or 0) become missing values, handled the same way as gaps in
    the training data (rolling values need at least 5 of the 7 days, as in build_features).
    Raises ValueError if an input is outside what the model was trained on.
    """
    validate_inputs(item, market, ptype, last7, price_13, price_27, other_market, other_type)
    p = np.array([float(v) if _known(v) else np.nan for v in last7])
    p13 = float(price_13) if _known(price_13) else np.nan
    p27 = float(price_27) if _known(price_27) else np.nan
    p0 = p[-1]
    row = {"Item": item, "Market": market, "Type": ptype,
           "month": date.month, "dow": date.weekday(),
           "is_april": int(date.month == 4), "is_december": int(date.month == 12)}
    for l in [1, 2, 3, 6]:
        row[f"r_lag{l}"] = np.log(p[-1 - l] / p0)
    row["r_lag13"] = np.log(p13 / p0)
    row["r_lag27"] = np.log(p27 / p0)
    known = p[~np.isnan(p)]
    row["r_rm7"] = np.log(known.mean() / p0) if len(known) >= 5 else np.nan
    row["vol7"] = known.std(ddof=1) / p0 if len(known) >= 5 else np.nan
    m4w = np.nanmean([p0, p[0], p13, p27])
    row["r_m4w"] = np.log(m4w / p0)
    row["r_other_mkt"] = np.log(other_market / p0) if _known(other_market) else np.nan
    row["r_other_type"] = np.log(other_type / p0) if _known(other_type) else np.nan
    return pd.DataFrame([row])[FEATURES]
