import pytest

from fishcatch.config import load_params
from fishcatch.modeling import build_pipeline, fit_and_score, time_split
from helpers import make_clean


@pytest.fixture(scope="module")
def df():
    return make_clean(300, "2026-01-01", 181, 3)


def test_time_split_keeps_order(df):
    tr, va = time_split(df, "date", 0.2)
    assert len(tr) + len(va) == len(df) and tr["date"].max() <= va["date"].min()


@pytest.mark.parametrize("name", ["ridge", "random_forest", "gradient_boosting"])
def test_every_experiment_in_params_fits(df, name):
    p = load_params()
    exp = next(e for e in p["training"]["experiments"] if e["model"] == name)
    tr, va = time_split(df, "date", 0.2)
    pipe, mae_tr, mae_va = fit_and_score(exp, tr, va, p)
    assert mae_va > 0 and mae_tr > 0 and hasattr(pipe, "predict")


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        build_pipeline("magic", {}, ["a"], ["b"])
