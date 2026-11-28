"""Days 9-10: weekly demand data helpers and the LSTM forecaster."""
import numpy as np
import pandas as pd

from src.config import ROOT

DATA_PATH = ROOT / "data" / "store_item_demand.csv"
MODEL_PATH = ROOT / "models" / "demand_lstm.keras"
LOOK_BACK = 52   # weeks of history the models look at (one full year, so they can see the yearly pattern)


def load_weekly_sales(path=DATA_PATH):
    """Daily rows -> one clean weekly sales series per store-item pair (rows = weeks, columns = series)."""
    sales = pd.read_csv(path).dropna()                      # drops a broken row at the end of the file
    sales["date"] = pd.to_datetime(sales["date"])
    sales[["store", "item"]] = sales[["store", "item"]].astype(int)

    # keep only store-item pairs that have a sales value for every day
    n_days = sales["date"].nunique()
    sales = sales[sales.groupby(["store", "item"])["sales"].transform("size") == n_days].copy()
    sales["series"] = "store " + sales["store"].astype(str) + " item " + sales["item"].astype(str)

    weekly = sales.groupby("series").resample("W", on="date")["sales"].sum().unstack(0)

    # drop weeks that are only partly in the data
    days_in_week = pd.Series(1, index=pd.to_datetime(sorted(sales["date"].unique()))).resample("W").sum()
    return weekly.loc[days_in_week[days_in_week == 7].index]


def make_windows(weekly, look_back=LOOK_BACK, horizon=1):
    """Cut every store's series into (look-back weeks -> next weeks) examples.

    Each window is divided by its own average, so the model learns the shape of demand
    and works for small and big sellers alike. Multiply by `scale` to get sales back.
    """
    X, y, scales, names, starts = [], [], [], [], []
    for name in weekly.columns:
        values = weekly[name].to_numpy(dtype="float32")
        for i in range(len(values) - look_back - horizon + 1):
            window = values[i:i + look_back]
            scale = window.mean()
            if scale == 0:
                continue
            X.append(window / scale)
            y.append(values[i + look_back:i + look_back + horizon] / scale)
            scales.append(scale)
            names.append(name)
            starts.append(i + look_back)       # week number of the first week being predicted
    return (np.array(X)[..., np.newaxis], np.array(y), np.array(scales),
            np.array(names), np.array(starts))


def split_by_time(starts, horizon, n_weeks, val_weeks=8, test_weeks=12):
    """Train on the past, validate on the weeks after it, test on the most recent weeks."""
    test_start = n_weeks - test_weeks
    val_start = test_start - val_weeks
    is_train = starts + horizon <= val_start
    is_val = (starts >= val_start) & (starts + horizon <= test_start)
    is_test = starts >= test_start
    return is_train, is_val, is_test


_model = None


def forecast_next_week(recent_sales):
    """recent_sales: the last 52 weekly sales of one store-item. Returns next week's forecast."""
    global _model
    if _model is None:
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH)
    values = np.array(recent_sales, dtype="float32")
    scale = values.mean()
    pred = _model.predict((values / scale).reshape(1, LOOK_BACK, 1), verbose=0)[0, 0]
    return round(float(pred * scale), 1)
