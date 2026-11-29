import pytest
from fastapi.testclient import TestClient

from app import main
from fishcatch.config import load_params
from fishcatch.modeling import build_pipeline, features_of
from helpers import make_clean


@pytest.fixture(scope="session")
def tiny_model():
    """A small real pipeline trained on fake data built right here (tests never need the CSVs)."""
    p = load_params()
    df = make_clean(200, "2026-01-01", 100, 11)
    pipe = build_pipeline("ridge", {"alpha": 1.0}, p["data"]["numeric"], p["data"]["categorical"])
    pipe.fit(features_of(df, p), df[p["data"]["target"]])
    return pipe


@pytest.fixture()
def client(tiny_model, monkeypatch):
    monkeypatch.setattr(main, "_model", tiny_model)
    return TestClient(main.app)


GOOD = {"trip_hours": 8, "distance_from_shore_km": 30, "crew": 5, "wave_height_m": 1.2,
        "water_temp_c": 27, "net_length_m": 200, "boat": "trawler", "harbour": "Lagoon"}


@pytest.fixture()
def good():
    return dict(GOOD)
