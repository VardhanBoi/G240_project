"""The seven data-problem checks (handbook section 7).
Every function takes DataFrames and returns a plain dict, so it is easy to test and to
write into findings.yaml. Nothing here is hard-coded to one dataset."""
import re

import numpy as np
import pandas as pd

from fishcatch.categories import normalise_series

UNIT_FACTORS = (10, 12, 60, 100, 1000)


def _numeric_cols(df, skip=()):
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]


# 1 ---------------------------------------------------------------- leaking column
def find_leaking_columns(train, holdout, target, corr_threshold=0.98):
    missing = [c for c in train.columns if c not in holdout.columns and c != target]
    high_corr = []
    y = train[target]
    for c in _numeric_cols(train, skip=(target,)):
        r = train[c].corr(y)
        if pd.notna(r) and abs(r) >= corr_threshold:
            high_corr.append({"column": c, "corr": round(float(r), 4)})
    leak = list(dict.fromkeys(missing + [d["column"] for d in high_corr if d["column"] in missing]))
    return {"present": bool(leak), "columns": leak, "missing_from_holdout": missing,
            "high_corr_with_target": high_corr}


# 2 ------------------------------------------------------------------ unit mix-up
def find_unit_mixups(df, numeric_cols, group_cols, factors=UNIT_FACTORS, tol=0.12, min_rows=5):
    """Per group value, take the median of a column. The REFERENCE is the median of those group
    medians, so one odd group cannot drag the reference (3+ groups). A group whose median is about
    `factor` times (or 1/factor times) the reference used another unit."""
    found = []
    for g in group_cols:
        for col in numeric_cols:
            sub = df[[g, col]].dropna()
            sizes = sub.groupby(g)[col].size()
            med = sub.groupby(g)[col].median()[sizes >= min_rows]
            if len(med) < 2 or (med <= 0).any():
                continue
            for val, m in med.items():
                ref = float(med.drop(val).iloc[0]) if len(med) == 2 else float(med.median())
                ratio = float(m) / ref
                best = min(factors, key=lambda f: abs(np.log(ratio / f if ratio >= 1 else ratio * f)))
                err = abs(np.log(ratio / best if ratio >= 1 else ratio * best))
                if err < tol:
                    found.append({"group_col": g, "group_value": str(val), "column": col,
                                  "factor": int(best), "direction": "larger" if ratio >= 1 else "smaller",
                                  "median_ratio": round(ratio, 3)})
    return {"present": bool(found), "items": found}


def fix_units(df, items):
    """Bring a unit-mixed group back to the unit used by everyone else."""
    out = df.copy()
    for it in items:
        mask = out[it["group_col"]] == it["group_value"]
        if it["direction"] == "larger":
            out.loc[mask, it["column"]] = out.loc[mask, it["column"]] / it["factor"]
        else:
            out.loc[mask, it["column"]] = out.loc[mask, it["column"]] * it["factor"]
    return out


# 3 ----------------------------------------------------------------- sentinel value
def _sentinel_pattern(v):
    if v == -1:
        return True
    if float(v) == int(v):
        s = str(abs(int(v)))
        return len(s) >= 2 and set(s) == {"9"}
    return False


def find_sentinels(df, numeric_cols, min_count=3):
    items = []
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        for v, c in s.value_counts().items():
            if c < min_count:
                continue
            rest = s[s != v]
            if rest.empty:
                continue
            span = rest.max() - rest.min()
            outside = v < rest.min() or v > rest.max()
            far = v < rest.min() - span or v > rest.max() + span
            if (_sentinel_pattern(v) and outside) or far:
                items.append({"column": col, "value": float(v), "count": int(c)})
    return {"present": bool(items), "items": items}


def mask_sentinels(df, items):
    out = df.copy()
    for it in items:
        out.loc[out[it["column"]] == it["value"], it["column"]] = np.nan
    return out


# 4 ---------------------------------------------------------------- duplicate rows
def find_duplicates(df, id_col=None):
    n = int(df.duplicated().sum())
    ignoring_id = int(df.drop(columns=[id_col]).duplicated().sum()) if id_col in df.columns else n
    return {"present": n > 0, "count": n, "count_ignoring_id": ignoring_id}


# 5 ------------------------------------------------------------------ stuck sensor
def find_stuck_sensors(df, numeric_cols, date_col, id_col=None, ignore_values=None,
                       min_days=10):
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([date_col] + ([id_col] if id_col else []), kind="mergesort").reset_index(drop=True)
    ignore_values = ignore_values or {}
    items = []
    for col in numeric_cols:
        s = d[col]
        continuous = s.nunique() > 20
        min_rows = 6 if continuous else 30
        run = (s != s.shift()).cumsum()
        best = None
        for _, idx in d.groupby(run).groups.items():
            idx = list(idx)
            v = s.iloc[idx[0]]
            if pd.isna(v) or v in ignore_values.get(col, ()):
                continue
            first, last = d.loc[idx, date_col].min(), d.loc[idx, date_col].max()
            if len(idx) >= min_rows and (last - first).days >= min_days:
                if best is None or len(idx) > best["rows"]:
                    best = {"column": col, "value": float(v), "rows": len(idx),
                            "first_date": first.strftime("%Y-%m-%d"), "last_date": last.strftime("%Y-%m-%d")}
        if best:
            items.append(best)
    return {"present": bool(items), "items": items}


def mask_stuck(df, items, date_col):
    out = df.copy()
    dates = pd.to_datetime(out[date_col])
    for it in items:
        m = (dates >= it["first_date"]) & (dates <= it["last_date"]) & np.isclose(out[it["column"]], it["value"])
        out.loc[m, it["column"]] = np.nan
    return out


# 6 ------------------------------------------------------------------ target typos
def find_target_typos(df, target, factor=10):
    v = np.sort(df[target].dropna().values)
    v = v[v > 0]
    n = len(v)
    none = {"present": False, "count": 0, "factor": factor, "threshold": None}
    if n < 20:
        return none
    ratios = v[1:] / v[:-1]
    lo = int(0.8 * n) - 1
    i = lo + int(np.argmax(ratios[lo:]))
    n_high = n - (i + 1)
    if ratios[i] < 2.0 or n_high == 0 or n_high / n > 0.10:
        return none
    high, bulk = v[i + 1:], v[: i + 1]
    if np.median(high) / np.median(bulk) < 5 or (high / factor).max() > bulk.max() * 1.3:
        return none
    return {"present": True, "count": int(n_high), "factor": factor, "threshold": float(high.min()),
            "gap_below": float(v[i]), "max_typo": float(high.max())}


# 7 ------------------------------------------------------------- spelling variants
def find_spelling_variants(train, later, text_cols):
    items = []
    for col in text_cols:
        true_levels = sorted(later[col].dropna().astype(str).unique())
        raw = train[col].dropna().astype(str)
        raw_levels = sorted(raw.unique())
        bad = [x for x in raw_levels if x not in true_levels]
        if bad:
            mapping = normalise_series(pd.Series(bad), true_levels)
            items.append({"column": col, "true_levels": len(true_levels), "raw_levels": len(raw_levels),
                          "levels": true_levels,
                          "variants": {b: (None if pd.isna(m) else m) for b, m in zip(bad, mapping)}})
    return {"present": bool(items), "items": items}


# ---------------------------------------------------------------------- run all
def run_all_checks(train, later, holdout, params):
    d = params["data"]
    target, date_col, id_col = d["target"], d["date_col"], d["id_col"]
    text_cols = d["categorical"]

    report = {}
    report["spelling_variants"] = find_spelling_variants(train, later, text_cols)
    report["duplicate_rows"] = find_duplicates(train, id_col)
    report["leaking_column"] = find_leaking_columns(train, holdout, target)

    work = train.copy()
    for it in report["spelling_variants"]["items"]:       # work on tidy group labels
        work[it["column"]] = normalise_series(work[it["column"]].astype(str), it["levels"])
    work = work.drop_duplicates()
    leak = report["leaking_column"]["columns"]
    num = _numeric_cols(work, skip=(id_col, date_col) + tuple(leak))

    report["sentinel_value"] = find_sentinels(train, num)
    work = mask_sentinels(work, report["sentinel_value"]["items"])

    report["unit_mixup"] = find_unit_mixups(work, num, text_cols)
    work = fix_units(work, report["unit_mixup"]["items"])

    ignore = {}
    for it in report["sentinel_value"]["items"]:
        ignore.setdefault(it["column"], set()).add(it["value"])
    report["stuck_sensor"] = find_stuck_sensors(work, [c for c in num if c != target], date_col, id_col, ignore)
    report["target_typos"] = find_target_typos(work, target)
    report["rows_in_train"] = int(len(train))
    return report
