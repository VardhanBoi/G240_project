"""Spelling clean-up for text columns (boat, harbour): 'RAI.', 'rain ' -> 'rain'."""
import difflib
import re

import pandas as pd


def _key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def canonical(value, levels, cutoff=0.6):
    """Return the true level that `value` is a spelling of, or None if nothing is close."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    lookup = {_key(level): level for level in levels}
    k = _key(value)
    if k in lookup:
        return lookup[k]
    starts = [lv for key, lv in lookup.items() if len(k) >= 2 and key.startswith(k)]
    if len(starts) == 1:                      # abbreviations: 'cou.' -> country_boat, 'tra.' -> trawler
        return starts[0]
    close = difflib.get_close_matches(k, list(lookup), n=1, cutoff=cutoff)
    return lookup[close[0]] if close else None


def normalise_series(series, levels, cutoff=0.6):
    """Map every spelling to its true level; unknown text becomes NaN."""
    cache = {}
    out = []
    for v in series.tolist():
        if v not in cache:
            cache[v] = canonical(v, levels, cutoff)
        out.append(cache[v])
    return pd.Series(out, index=series.index, dtype="object")
