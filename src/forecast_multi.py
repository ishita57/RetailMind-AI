"""Day 10: multi-week demand forecasts for procurement."""
import numpy as np

from src.config import ROOT
from src.forecast import LOOK_BACK

MODEL_PATH = ROOT / "models" / "demand_seq2seq.keras"
_model = None


def forecast_weeks(recent_sales, weeks=4):
    """recent_sales: the last 52 weekly sales of one store-item. Returns up to the next 4 weekly forecasts."""
    global _model
    if _model is None:
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH)
    values = np.array(recent_sales, dtype="float32")
    scale = values.mean()
    pred = _model.predict((values / scale).reshape(1, LOOK_BACK, 1), verbose=0)[0, :, 0] * scale
    return [round(float(v), 1) for v in pred[:weeks]]
