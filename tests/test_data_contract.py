"""Contract tests on the REAL files. They are skipped in CI (CSVs are not in git) and run on your laptop."""
import pandas as pd
import pytest

from fishcatch.cleaning import clean_train
from fishcatch.config import load_params, path_of
from fishcatch.utils import read_json

P = load_params()
needs_data = pytest.mark.skipif(not (path_of("train_csv", P).exists() and path_of("findings_json", P).exists()),
                                reason="real data not present (normal in CI)")


@needs_data
def test_cleaned_train_matches_the_contract():
    clean = clean_train(pd.read_csv(path_of("train_csv", P)), read_json(path_of("findings_json", P)), P)
    d = P["data"]
    assert clean[d["target"]].notna().all() and (clean[d["target"]] > 0).all()
    assert set(clean["boat"].dropna()) <= set(d["categories"]["boat"])
    assert not clean.duplicated().any()


@needs_data
def test_cleaned_train_looks_like_later():
    later = pd.read_csv(path_of("later_csv", P))
    clean = clean_train(pd.read_csv(path_of("train_csv", P)), read_json(path_of("findings_json", P)), P)
    for c in P["data"]["numeric"]:
        assert clean[c].max() < 10 * later[c].max(), f"{c} still has a unit problem"
    assert clean[P["data"]["target"]].max() < 3 * later[P["data"]["target"]].max()
