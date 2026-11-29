import pytest

from fishcatch.config import load_params
from fishcatch.modeling import build_pipeline, features_of
from fishcatch.monitoring import mae_by_group, worst_group
from helpers import make_clean


def test_mae_by_group_covers_every_harbour_and_finds_worst():
    p = load_params()
    df = make_clean(300, "2026-01-01", 100, 4)
    pipe = build_pipeline("ridge", {"alpha": 1.0}, p["data"]["numeric"], p["data"]["categorical"])
    pipe.fit(features_of(df, p), df["catch_kg"])
    shifted = df.copy()
    shifted.loc[shifted.harbour == "Lagoon", "catch_kg"] += 200       # make Lagoon clearly worst
    res = mae_by_group(pipe, shifted, p)
    assert set(res) == {"North Jetty", "South Jetty", "Lagoon"}
    assert worst_group(res) == "Lagoon"
