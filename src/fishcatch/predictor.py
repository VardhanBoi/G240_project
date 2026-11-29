"""Turn one validated request into a prediction."""
import pandas as pd

from fishcatch.config import load_params

_P = load_params()
FEATURES = _P["data"]["numeric"] + _P["data"]["categorical"]


def to_frame(payload: dict) -> pd.DataFrame:
    return pd.DataFrame([{c: payload[c] for c in FEATURES}])


def predict_one(model, payload: dict) -> float:
    return max(0.0, float(model.predict(to_frame(payload))[0]))
