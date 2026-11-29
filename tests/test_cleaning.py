import pytest

from fishcatch.cleaning import clean_train, normalise_categories
from fishcatch.config import load_params
from fishcatch.data_checks import run_all_checks
from helpers import make_bundle


@pytest.fixture(scope="module")
def pair():
    train, later, holdout = make_bundle()
    p = load_params()
    f = run_all_checks(train, later, holdout, p)
    return train, clean_train(train, f, p), later, p


def test_rows_and_leak_removed(pair):
    train, clean, *_ = pair
    assert len(clean) == len(train) - 15
    assert "ticket_weight_kg" not in clean.columns


def test_no_sentinel_and_units_fixed(pair):
    _, clean, *_ = pair
    assert clean["water_temp_c"].min() > 0 or clean["water_temp_c"].isna().any()
    assert (clean["water_temp_c"].dropna() > 0).all()
    assert clean["distance_from_shore_km"].max() < 100


def test_target_typos_repaired(pair):
    _, clean, later, _ = pair
    assert clean["catch_kg"].max() < 2 * later["catch_kg"].max()


def test_categories_are_tidy(pair):
    _, clean, _, p = pair
    assert set(clean["boat"].dropna().unique()) <= set(p["data"]["categories"]["boat"])


def test_normalise_categories_for_new_data(pair):
    *_, p = pair
    import pandas as pd
    df = pd.DataFrame({"boat": [" TRAWLER", "motorised"], "harbour": ["lagoon", "south jetty"]})
    out = normalise_categories(df, p)
    assert list(out["boat"]) == ["trawler", "motorised"] and list(out["harbour"]) == ["Lagoon", "South Jetty"]
