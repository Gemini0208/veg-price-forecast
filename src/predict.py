"""Load the saved model and make forecasts. Used by the notebook (to check the saved
files) and by the Streamlit app, so both predict in exactly the same way."""
import json
from pathlib import Path

import numpy as np
from pandas.api.types import CategoricalDtype

from .features import FEATURES, ITEMS, MARKETS, TYPES

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
CAT_TYPES = {"Item": CategoricalDtype(ITEMS), "Market": CategoricalDtype(MARKETS),
             "Type": CategoricalDtype(TYPES)}


class Forecaster:
    """Wraps the final model. `components` in model_meta.json says which models
    it averages: ["catboost"], ["lightgbm"] or ["catboost", "lightgbm"] (voting)."""

    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        with open(model_dir / "model_meta.json") as f:
            self.meta = json.load(f)
        self.models = []
        for name in self.meta["components"]:
            if name == "catboost":
                from catboost import CatBoostRegressor
                m = CatBoostRegressor()
                m.load_model(str(model_dir / "catboost_model.cbm"))
                self.models.append(("catboost", m))
            elif name == "lightgbm":
                import lightgbm as lgb
                m = lgb.Booster(model_file=str(model_dir / "lightgbm_model.txt"))
                self.models.append(("lightgbm", m))
            else:
                raise ValueError(f"Unknown model component: {name}")

    def predict_log(self, X):
        """Predicted log ratio y_hat for each row of X (the voting average if there are two models)."""
        X = X[FEATURES]
        preds = []
        for name, m in self.models:
            if name == "catboost":
                preds.append(m.predict(X))
            else:
                preds.append(m.predict(X.astype(CAT_TYPES)))
        return np.mean(preds, axis=0)

    def predict_price(self, X, today_price):
        """Forecast of the next-7-market-day average price, in Rs/kg."""
        return np.asarray(today_price, dtype=float) * np.exp(self.predict_log(X))

    def price_range(self, X, today_price, item):
        """Forecast and likely range for one row: (forecast, low, high) in Rs/kg.

        The range should hold `range_level_pct` % of outcomes (set in the notebook, step 3.9). It comes
        from the validation errors of each vegetable."""
        y_hat = float(self.predict_log(X)[0])
        p0 = float(np.asarray(today_price).ravel()[0])
        lo = p0 * np.exp(y_hat + self.meta["resid_lo"][item])
        hi = p0 * np.exp(y_hat + self.meta["resid_hi"][item])
        return p0 * np.exp(y_hat), lo, hi
