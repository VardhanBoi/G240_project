import numpy as np

from fishcatch.psi import psi, psi_report


def test_identical_samples_have_near_zero_psi():
    x = np.random.default_rng(0).normal(0, 1, 2000)
    assert psi(x, x) < 1e-6


def test_shifted_sample_has_large_psi_and_is_ranked_first():
    r = np.random.default_rng(1)
    import pandas as pd
    a = pd.DataFrame({"same": r.normal(0, 1, 1000), "moved": r.normal(0, 1, 1000)})
    b = pd.DataFrame({"same": r.normal(0, 1, 1000), "moved": r.normal(2, 1, 1000)})
    rep = psi_report(a, b, ["same", "moved"])
    assert rep["psi"]["moved"] > 0.25 > rep["psi"]["same"] and rep["most_drifted_feature"] == "moved"


def test_integer_column_with_few_values_does_not_crash():
    a = np.random.default_rng(2).integers(2, 6, 500)
    assert psi(a, a) < 1e-6
