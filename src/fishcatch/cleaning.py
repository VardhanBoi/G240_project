"""Cleaning driven by the findings of data_checks (reports/data_findings.json).
Order matters and matches run_all_checks: spelling -> duplicates -> leak -> sentinels ->
units -> stuck sensor -> target typos."""
import pandas as pd

from fishcatch.categories import normalise_series
from fishcatch.data_checks import fix_units, mask_sentinels, mask_stuck


def normalise_categories(df, params):
    """Tidy boat/harbour spellings using the true levels in params.yaml (also used on later/holdout)."""
    out = df.copy()
    for col, levels in params["data"]["categories"].items():
        if col in out.columns:
            out[col] = normalise_series(out[col].astype(str), levels)
    return out


def clean_train(train, findings, params):
    d = params["data"]
    date_col, target = d["date_col"], d["target"]
    df = train.copy()
    for it in findings["spelling_variants"]["items"]:
        df[it["column"]] = normalise_series(df[it["column"]].astype(str), it["levels"])
    df = df.drop_duplicates()
    df = df.drop(columns=[c for c in findings["leaking_column"]["columns"] if c in df.columns])
    df = mask_sentinels(df, findings["sentinel_value"]["items"])
    df = fix_units(df, findings["unit_mixup"]["items"])
    df = mask_stuck(df, findings["stuck_sensor"]["items"], date_col)
    tt = findings["target_typos"]
    if tt["present"]:
        big = df[target] >= tt["threshold"]
        df.loc[big, target] = df.loc[big, target] / tt["factor"]
    df[date_col] = pd.to_datetime(df[date_col])
    return df.dropna(subset=[target]).sort_values(date_col, kind="mergesort").reset_index(drop=True)


def cleaning_summary(raw, clean):
    return {"rows_before": int(len(raw)), "rows_after": int(len(clean)),
            "rows_removed": int(len(raw) - len(clean)),
            "missing_cells_left": {c: int(n) for c, n in clean.isna().sum().items() if n}}
