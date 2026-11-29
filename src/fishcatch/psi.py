"""Population Stability Index: how far has a column's distribution moved?
Bins = quantiles of the TRAIN column (10 bins). PSI < 0.1 stable, 0.1-0.25 some shift, > 0.25 large shift."""
import numpy as np
import pandas as pd


def psi(expected, actual, bins=10, eps=1e-4):
    expected = np.asarray(pd.Series(expected).dropna(), dtype=float)
    actual = np.asarray(pd.Series(actual).dropna(), dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))   # integer columns may give < 10 bins
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_report(train_clean, later, columns, bins=10):
    scores = {c: psi(train_clean[c], later[c], bins) for c in columns}
    return {"psi": scores, "most_drifted_feature": max(scores, key=scores.get), "bins": bins}
