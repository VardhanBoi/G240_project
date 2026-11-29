import pandas as pd
import pytest

from fishcatch.retrain import promotion_decision, split_later


def test_split_is_70_30_in_order():
    df = pd.DataFrame({"date": pd.date_range("2026-07-01", periods=300), "x": range(300)})
    a, b = split_later(df, 0.7)
    assert len(a) == 210 and len(b) == 90 and a["date"].max() < b["date"].min()


@pytest.mark.parametrize("m1,m2,expected", [(100, 94, "promote"), (100, 95, "promote"),
                                            (100, 95.1, "keep"), (100, 120, "keep")])
def test_promotion_needs_at_least_five_percent(m1, m2, expected):
    assert promotion_decision(m1, m2, 0.05)["decision"] == expected
